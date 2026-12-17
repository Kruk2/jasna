# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Measure the memory figures the cost table (``jasna/memory_costs.py``) has no measurement for, and
print each as a ready ``Cost(..., Provenance("measured", ...))`` line to paste into the table.

Subcommands:

``writers``  Whole-card VRAM that the GPU video decoder, the GPU video encoder, frame generation and each
             upscaler add to a job. The same short job (no restoration) runs once per setting in a
             child process. The peak whole-card use is compared with the run that has every setting
             off. Windows reads the GPU adapters' dedicated memory counter (every vendor, every
             process; the busiest adapter counts). Linux reads the driver's device-wide figure. Needs
             an otherwise idle GPU.
``denoise``  The LTX denoise's activation peak for one canvas, with the transformer's resident blocks
             sized for a card capped to ``--cap-gib`` (the allocator refuses anything past the cap).
             Prints the "resident blocks" and "window groups" memory lines, so the peak can be compared
             with the activation reserve and the window formulas.
``budget``   Windows: this process's budget against NVML's device-wide free VRAM, once a second, through
             phases the script announces (idle, a browser open, this window unfocused).
``commit``   The commit (Windows) or resident memory (Linux) that a Jasna command's processes reach,
             and the system's commit limit. Run it once with a small page file.

Usage:
    python scripts/measure_memory_costs.py writers --clip CLIP [--upscale span realplksr rtx-super-res]
    python scripts/measure_memory_costs.py denoise --cap-gib 12 --canvas 768 [--transformer FILE]
    python scripts/measure_memory_costs.py budget [--phase-seconds 300]
    python scripts/measure_memory_costs.py commit --what "an LTX job" -- --input CLIP --output OUT \\
        --restoration-model-name ltx
"""

import argparse
import csv
import ctypes
import datetime
import logging
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import psutil
import torch

from jasna.gpu_memory import GpuReading, read_gpu_memory
from jasna.memory_costs import GIB, MIB
from jasna.os_utils import committable_bytes

JASNA_COMMAND = (sys.executable, "-c", "import sys; from jasna.main import main; sys.argv[0] = 'jasna'; main()")
SOFTWARE_DECODE = {"JASNA_DECODE_BACKEND": "pyav-sw"}
BUDGET_PHASES = (
    ("idle", "leave the desktop as it is"),
    ("browser", "open a web browser with a video playing"),
    ("unfocused", "keep the browser open and click into another window, away from this one"),
)


def measured_line(name: str, size: int, card: str, what: str) -> str:
    """A cost table entry for ``size`` bytes measured on ``card`` today, rounded up to a whole MiB."""
    day = datetime.date.today().isoformat()
    return f'{name} = Cost({math.ceil(max(0, size) / MIB)} * MIB, Provenance("measured", "{card}, {day}: {what}"))'


def busiest_adapter_bytes(row: list[str]) -> int | None:
    """The largest dedicated VRAM use of any adapter in one row of ``typeperf``'s CSV; None for its header and
    its closing lines."""
    values = row[1:]
    if not values or not all(value.replace(".", "", 1).isdigit() for value in values):
        return None
    return int(max(float(value) for value in values))


def card_name(device: torch.device) -> str:
    return f"{torch.cuda.get_device_name(device)} {round(torch.cuda.mem_get_info(device)[1] / GIB)} GB"


class WholeCardUse:
    """VRAM in use on the whole card, by every process, sampled while a child runs."""

    def __init__(self, device: torch.device) -> None:
        self._device = device
        self.samples: list[int] = []
        self._stop = threading.Event()
        self._counter: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> "WholeCardUse":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._counter is not None:
            self._counter.kill()
        self._thread.join()

    def _run(self) -> None:
        if sys.platform == "win32":
            self._sample_adapter_counter()
        else:
            while not self._stop.wait(0.25):
                self.samples.append(read_gpu_memory(self._device).used)

    def _sample_adapter_counter(self) -> None:
        self._counter = subprocess.Popen(
            ["typeperf", r"\GPU Adapter Memory(*)\Dedicated Usage", "-si", "1"],
            stdout=subprocess.PIPE, text=True,
        )
        for row in csv.reader(self._counter.stdout):
            used = busiest_adapter_bytes(row)
            if used is not None:
                self.samples.append(used)


def run_jasna(arguments: list[str], environment: dict[str, str], device: torch.device) -> tuple[int, int]:
    """Whole-card use before a Jasna run and at its peak."""
    with WholeCardUse(device) as idle:
        time.sleep(10)
    with WholeCardUse(device) as during:
        subprocess.run([*JASNA_COMMAND, *arguments], env={**os.environ, **environment}, check=True)
    return min(idle.samples), max(during.samples)


def writers(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    clip_height = int(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height", "-of", "csv=p=0",
         str(args.clip)], capture_output=True, text=True, check=True).stdout.strip())
    settings: dict[str, tuple[list[str], dict[str, str], str]] = {
        "BASE": (["--video-encoder", "cpu"], SOFTWARE_DECODE, "a job with every GPU writer setting off"),
        "VIDEO_DECODER": (["--video-encoder", "cpu"], {"JASNA_DECODE_BACKEND": "auto"}, "the GPU video decoder"),
        "VIDEO_ENCODER": (["--video-encoder", "gpu"], SOFTWARE_DECODE, f"the GPU video encoder ({args.codec})"),
    }
    if not args.no_frame_generation:
        settings["FRAME_GENERATION"] = (["--video-encoder", "cpu", "--frame-generation", "2x"], SOFTWARE_DECODE,
                                        "2x frame generation")
    if clip_height < args.upscale_height:
        for model in args.upscale:
            settings[f"UPSCALER_{model.upper().replace('-', '_')}"] = (
                ["--video-encoder", "cpu", "--upscale", model, "--upscale-height", str(args.upscale_height)],
                SOFTWARE_DECODE, f"the {model} upscaler to {args.upscale_height} px",
            )
    card = card_name(device)
    held: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="jasna-memory-costs-") as work:
        for index, (name, (extra, environment, _)) in enumerate(settings.items()):
            output = Path(work) / f"{index}.mp4"
            idle, peak = run_jasna(["--input", str(args.clip), "--output", str(output), "--device", args.device,
                                    "--restoration-model-name", "none", "--codec", args.codec, "--no-progress", *extra],
                                   environment, device)
            held[name] = peak - idle
            print(f"{name}: {peak / MIB:.0f} MiB at peak, {idle / MIB:.0f} MiB before")
    for name, (_, _, what) in settings.items():
        if name != "BASE":
            print(measured_line(f"{name}_{clip_height}P", held[name] - held["BASE"], card,
                                f"whole-card VRAM {what} adds to a {clip_height}p job"))


def capped_reading(cap: int) -> Callable[[torch.device], GpuReading]:
    """A reading of a card of ``cap`` bytes that nothing but this process's allocator uses."""
    return lambda device: GpuReading(total=cap, view=max(0, cap - torch.cuda.memory_reserved(device)))


def denoise(args: argparse.Namespace) -> None:
    from benchmark_ltx_denoise import references, run_chain

    from jasna.engine_paths import configure_torch_compile_cache
    from jasna.ltx.model_files import LtxModelFiles
    from jasna.ltx.sampler import LtxTransformer, TransformerSource

    device = torch.device(args.device)
    cap = args.cap_gib * GIB
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / torch.cuda.mem_get_info(device)[1]), device)
    configure_torch_compile_cache()
    memory_lines = logging.getLogger("jasna.gpu_memory")
    memory_lines.setLevel(logging.DEBUG)
    memory_lines.addHandler(logging.StreamHandler(sys.stdout))
    weights = args.transformer or LtxModelFiles.placeholder(args.model, fast=False).transformer
    transformer = LtxTransformer(TransformerSource(weights), device, capped_reading(cap))
    refs = references(args.windows, args.canvas, device)
    run_chain(transformer, refs, 1)
    torch.cuda.synchronize(device)
    loaded = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    run_chain(transformer, refs, len(transformer.conditions))
    peak = torch.cuda.max_memory_allocated(device) - loaded
    print(measured_line(
        f"DENOISE_ACTIVATIONS_{args.canvas}", peak, f"{card_name(device)} capped to {args.cap_gib} GiB",
        f"denoise activation peak of {args.windows} {args.canvas} px windows ({args.model}), "
        f"{transformer.blocks.resident} of {transformer.blocks.count} blocks resident",
    ))


def _cuda_device_luid(device: torch.device) -> bytes:
    driver = ctypes.WinDLL("nvcuda.dll")
    handle, luid, node_mask = ctypes.c_int(), ctypes.create_string_buffer(8), ctypes.c_uint()
    for status in (driver.cuInit(0), driver.cuDeviceGet(ctypes.byref(handle), device.index or 0),
                   driver.cuDeviceGetLuid(luid, ctypes.byref(node_mask), handle)):
        if status != 0:
            raise RuntimeError(f"CUDA driver call failed ({status})")
    return luid.raw


def budget(args: argparse.Namespace) -> None:
    """Windows NVIDIA: NVML gives the device-wide free figure this is compared with."""
    from jasna import windows_gpu_memory

    device = torch.device(args.device)
    torch.cuda.init()
    luid = _cuda_device_luid(device)
    card = card_name(device)
    for phase, instruction in BUDGET_PHASES:
        input(f"\nNext: {phase}. Please {instruction}, then press Enter here.")
        print(f"Sampling for {args.phase_seconds} s...")
        short = []
        for _ in range(args.phase_seconds):
            budget_bytes, usage = windows_gpu_memory.process_video_memory(luid)
            reading = read_gpu_memory(device)
            short.append(reading.device_free - (budget_bytes - usage))
            print(f"budget {budget_bytes / MIB:.0f} MiB, used {usage / MIB:.0f} MiB, "
                  f"device free {reading.device_free / MIB:.0f} MiB, view {reading.view / MIB:.0f} MiB")
            time.sleep(1)
        print(measured_line(
            f"WINDOWS_BUDGET_SHORT_OF_DEVICE_FREE_{phase.upper()}", max(short), card,
            f"most the Windows budget left this process under the device-wide free VRAM, {phase}",
        ))


def commit(args: argparse.Namespace) -> None:
    """Peak commit of each Jasna process, and the least commit the system had left, while the command runs."""
    arguments = args.jasna_arguments[1:] if args.jasna_arguments[:1] == ["--"] else args.jasna_arguments
    child = subprocess.Popen([*JASNA_COMMAND, *arguments])
    root = psutil.Process(child.pid)
    peaks: dict[int, tuple[str, int]] = {}
    least_left = committable_bytes()
    while child.poll() is None:
        least_left = min(least_left, committable_bytes())
        for process in [root, *root.children(recursive=True)]:
            try:
                info = process.memory_info()
                held = info.private if sys.platform == "win32" else info.rss
                name = " ".join(process.cmdline()[:3])
            except psutil.Error:
                continue
            peaks[process.pid] = (name, max(held, peaks.get(process.pid, ("", 0))[1]))
        time.sleep(0.5)
    if child.returncode:
        raise SystemExit(f"the Jasna command failed ({child.returncode})")
    ram, page_file = psutil.virtual_memory().total, psutil.swap_memory().total
    print(f"RAM {ram / GIB:.1f} GiB, page file {page_file / GIB:.1f} GiB, least commit left {least_left / GIB:.1f} GiB")
    for name, held in sorted(peaks.values(), key=lambda entry: -entry[1]):
        print(f"{held / MIB:8.0f} MiB  {name}")
    largest = max(peaks.values(), key=lambda entry: entry[1])
    card = card_name(torch.device(args.device))
    print(measured_line("LARGEST_PROCESS_COMMIT", largest[1], card,
                        f"peak commit of the largest Jasna process, {ram / GIB:.0f} GiB RAM and a {page_file / GIB:.0f} "
                        f"GiB page file: {args.what}"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cuda:0")
    commands = parser.add_subparsers(dest="command", required=True)
    writer_parser = commands.add_parser("writers")
    writer_parser.add_argument("--clip", type=Path, required=True)
    writer_parser.add_argument("--codec", default="hevc")
    writer_parser.add_argument("--upscale", nargs="*", default=["span", "realplksr", "rtx-super-res"])
    writer_parser.add_argument("--upscale-height", type=int, default=2160)
    writer_parser.add_argument("--no-frame-generation", action="store_true", help="for cards without it (AMD)")
    denoise_parser = commands.add_parser("denoise")
    denoise_parser.add_argument("--cap-gib", type=int, required=True)
    denoise_parser.add_argument("--canvas", type=int, choices=(512, 768), required=True)
    denoise_parser.add_argument("--windows", type=int, default=3)
    denoise_parser.add_argument("--model", default="distilled")
    denoise_parser.add_argument("--transformer", type=Path)
    budget_parser = commands.add_parser("budget")
    budget_parser.add_argument("--phase-seconds", type=int, default=300)
    commit_parser = commands.add_parser("commit")
    commit_parser.add_argument("--what", required=True, help="the run in plain words, for the printed line")
    commit_parser.add_argument("jasna_arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    {"writers": writers, "denoise": denoise, "budget": budget, "commit": commit}[args.command](args)


if __name__ == "__main__":
    main()
