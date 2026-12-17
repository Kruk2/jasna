# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""LTX speed learned from finished runs, so a later run knows its time left once it is planned.

A profile (one JSON file) maps a key (Jasna version, GPU, transformer file, decode
budget: whole videos decode within the free VRAM, segments within a fixed budget, so their
decode tiling differs) to rates in
seconds: per pass a fixed part (model load, first-call compile), per frame-megapixel for
encode, per megapixel of window crop for compose (blending, which a frame without a mosaic
skips), and per full window of each canvas (a shorter window counts its share of a full
window's latent frames, ``windows.window_work``). Compose decodes the next window while it
blends frames, so it takes the longer of its decodes and its blending, and blending is learned
from the time its frame loop did not wait for a decode. Rates are warm: the first batch of a
pass and the first window of each canvas and length (each length compiles its own graphs) are
left out (encode learns from them what loading a length's graph costs, ``learned_graph_loads``),
and denoise leaves out each track's first step (a one-step model's tracks are timed
whole). Every finished run replaces the rates it measured.
The same pass timings make the summary logged at the end of every run (``run_summary``).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from jasna import __version__
from jasna.engine_paths import model_weights_dir
from jasna.ltx.windows import window_work
from jasna.os_utils import atomic_write

TIMED_PASSES = ("encode", "denoise", "compose")
SUMMARY_PASSES = ("scan", *TIMED_PASSES)


def profile_path() -> Path:
    return model_weights_dir() / "ltx-speed-profile.json"


SEGMENT_BUDGET = "segment"
FREE_VRAM_BUDGET = "free VRAM"


def profile_key(gpu: str, transformer: str, vaes: tuple[str, str], decode_budget: str) -> str:
    """``vaes``: the (encoder, decoder) sizes (``model_files.resolved_vaes``), which set the encode and
    compose rates; ``decode_budget``: ``SEGMENT_BUDGET`` or ``FREE_VRAM_BUDGET``."""
    return f"{__version__} | {gpu} | {transformer} | vae {'/'.join(vaes)} | decode {decode_budget}"


def model_profile_key(device, choice, decode_budget: str) -> str:
    """The profile key of the LTX model ``choice`` names, on ``device``. ``choice`` is a job's
    ``SessionConfig`` or the GUI's settings: both name the model, its precision and its VAEs alike."""
    import torch

    from jasna.ltx.model_files import resolved_vaes, transformer_name

    return profile_key(
        torch.cuda.get_device_name(device),
        transformer_name(choice.ltx_model, fast=choice.ltx_fast, previous=choice.ltx_previous_models),
        resolved_vaes(choice.ltx_model, choice.ltx_vae_encoder, choice.ltx_vae_decoder),
        decode_budget,
    )


def load_rates(path: Path, key: str) -> dict[str, float]:
    if not path.is_file():
        return {}
    return json.loads(path.read_text()).get(key, {})


def save_rates(path: Path, key: str, rates: dict[str, float]) -> None:
    """Merge ``rates`` into ``key``'s profile."""
    profiles = json.loads(path.read_text()) if path.is_file() else {}
    profiles[key] = {**profiles.get(key, {}), **rates}
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(path, "w") as stream:
        stream.write(json.dumps(profiles, indent=1, sort_keys=True))


@dataclass(frozen=True)
class Work:
    """What a run restores, known once the scan has planned it: ``windows`` the full windows of
    work per canvas (``Window.work``); ``crop_megapixels`` sums every window's crop over the
    frames it covers."""

    frames: int
    megapixels: float
    windows: dict[int, float]
    crop_megapixels: float

    def frame_units(self, stage: str, frames: int) -> dict[str, float]:
        """The units ``frames`` of the video stand for in ``stage``; compose's are their even
        share of the crops."""
        if stage == "encode":
            return {"encode/frame": frames * self.megapixels}
        if stage == "compose":
            return {"compose/crop": self.crop_megapixels * frames / self.frames if self.frames else 0.0}
        return {}

    def units(self, stage: str) -> dict[str, float]:
        units: dict[str, float] = {f"{stage}/window{canvas}": count for canvas, count in self.windows.items()}
        return {**units, **self.frame_units(stage, self.frames)}


@dataclass
class PassTiming:
    """One pass of a run: ``seconds`` since the previous pass ended (model load included);
    ``units`` it counted (frames, or window-steps for denoise); ``warm_seconds`` and
    ``warm_frames`` after its first batch; ``waited_seconds`` (compose) how long its frame
    loop waited for a window decode; ``windows`` the ``(canvas, frames, seconds)`` of each
    window in order (denoise: seconds per window, ``add_tracks``);
    ``steps`` (denoise) the ``(canvas, frames, seconds)`` of each window's timed steps."""

    seconds: float = 0.0
    units: int = 0
    warm_seconds: float = 0.0
    warm_frames: int = 0
    skipped_frames: int = 0
    waited_seconds: float = 0.0
    windows: list[tuple[int, int, float]] = field(default_factory=list)
    steps: list[tuple[int, int, float]] = field(default_factory=list)

    def add_tracks(
        self, canvas: int, frames: Sequence[int], steps: int, group_step_ends: list[tuple[int, float]]
    ) -> None:
        """Time the denoise of tracks that took each step together, whose windows run at
        ``frames`` (in order), from the ``(windows, seconds since the start)`` of each window
        group's step; a group step's seconds go to its windows by their ``window_work``. Several
        steps leave out the first group step, which carries the setup; a one-step model has only
        that one, so it is timed whole."""
        cold = 1 if steps > 1 else 0
        seconds = [0.0] * len(frames)
        timed_steps = [0] * len(frames)
        done, start = 0, 0.0
        for number, (count, end) in enumerate(group_step_ends):
            members = [(done + offset) % len(frames) for offset in range(count)]
            done += count
            if number >= cold:
                work = sum(window_work(frames[index]) for index in members)
                for index in members:
                    share = (end - start) * window_work(frames[index]) / work
                    self.steps.append((canvas, frames[index], share))
                    seconds[index] += share
                    timed_steps[index] += 1
            start = end
        for window_frames, window_seconds, count in zip(frames, seconds, timed_steps):
            if count:
                self.windows.append((canvas, window_frames, window_seconds / count * steps))


Samples = dict[int, list[tuple[int, float]]]
"""Per canvas, the ``(frames, seconds)`` of its windows."""


def _by_canvas(samples: list[tuple[int, int, float]]) -> Samples:
    by_canvas = defaultdict(list)
    for canvas, frames, seconds in samples:
        by_canvas[canvas].append((frames, seconds))
    return by_canvas


def warm_windows(stage: str, timing: PassTiming) -> Samples:
    """The windows of each canvas without the cold first window of each length: each length
    compiles its own graphs (denoise leaves out its first group step instead, ``PassTiming.add_tracks``)."""
    if stage == "denoise":
        return _by_canvas(timing.windows)
    seen = set()
    warm = []
    for canvas, frames, seconds in timing.windows:
        if (canvas, frames) in seen:
            warm.append((canvas, frames, seconds))
        seen.add((canvas, frames))
    return _by_canvas(warm)


ENCODER_GRAPH_SECONDS = 1.0 if sys.platform == "win32" else 0.5
"""What loading one compiled encoder graph costs a job until this PC has timed one: each window
length is a graph of its own, and loading it from the compile cache keeps the encoder from
encoding that long (RTX 5090 with a fast CPU: 0.9-1.4 s on Windows, about 0.5 s on Linux; a slow
CPU takes several times longer)."""


def _graph_rate(canvas: int, frames: int) -> str:
    return f"encode/graph{canvas}x{frames}"


def encoder_graph_seconds(rates: dict[str, float]) -> float:
    """What a job pays at least for every window length its compiled encoder runs at: the
    shortest graph load timed on this PC (``learned_graph_loads``), ``ENCODER_GRAPH_SECONDS``
    until one is."""
    loads = [seconds for name, seconds in rates.items() if name.startswith("encode/graph") and seconds > 0]
    return min(loads, default=ENCODER_GRAPH_SECONDS)


def compiles_a_graph(rates: dict[str, float], graphs: Iterable[tuple[int, int]]) -> bool:
    """Whether an encode pass that runs the ``(canvas, frames)`` ``graphs`` meets a window length
    for the first time on this PC: its graph compiles then, which can take minutes."""
    return any(_graph_rate(canvas, frames) not in rates for canvas, frames in graphs)


def learned_graph_loads(timing: PassTiming, rates: dict[str, float], known: dict[str, float]) -> dict[str, float]:
    """Per window length, what loading its encoder graph cost this encode pass: its first window
    beyond its warm encode (``rates``). A length ``known`` has not met compiles its graph instead
    (many times a load), so it is only noted (0) and timed the next time; the pass's first window
    carries the encoder's own start, and a graph still loaded from the last video costs next to
    nothing: neither says what a load costs, so both are left out."""
    loads: dict[str, float] = {}
    seen = set()
    for position, (canvas, frames, seconds) in enumerate(timing.windows):
        if (canvas, frames) in seen:
            continue
        seen.add((canvas, frames))
        name = _graph_rate(canvas, frames)
        if name not in known:
            loads[name] = 0.0
            continue
        warm = rates.get(f"encode/window{canvas}")
        if position == 0 or warm is None:
            continue
        load = seconds - warm * window_work(frames)
        if load >= ENCODER_GRAPH_SECONDS / 2:
            loads[name] = load
    return loads


def full_window_seconds(samples: list[tuple[int, float]]) -> float:
    """Seconds per full window of ``samples``, each counted by its ``window_work``."""
    return sum(seconds for _, seconds in samples) / sum(window_work(frames) for frames, _ in samples)


def variable_seconds(rates: dict[str, float], stage: str, units: dict[str, float]) -> float:
    """Seconds of ``stage``'s ``units`` without its fixed part; compose decodes windows while
    it blends frames, so it takes the longer of the two."""
    seconds = {name: rates[name] * count for name, count in units.items()}
    if stage == "compose":
        blending = seconds.pop("compose/crop", 0.0)
        return max(blending, sum(seconds.values()))
    return sum(seconds.values())


def pass_estimates(rates: dict[str, float], work: Work) -> dict[str, tuple[float, float]] | None:
    """``(fixed, per-unit)`` seconds of each timed pass, or None when a rate is missing."""
    estimates = {}
    for stage in TIMED_PASSES:
        units = work.units(stage)
        if any(name not in rates for name in [*units, f"{stage}/fixed"]):
            return None
        estimates[stage] = (rates[f"{stage}/fixed"], variable_seconds(rates, stage, units))
    return estimates


UNPROFILED_FIXED_SECONDS = 30.0
UNPROFILED_SECONDS_PER_VIDEO_SECOND = 5.0


def segment_estimate_seconds(
    path: Path, key: str, *, frames: int, fps: float, megapixels: float, window_hop: int
) -> float:
    """About how long a segment render of ``frames`` takes, for one mosaic at the 512 canvas:
    from the learned rates of the profile ``key`` (``model_profile_key`` with ``SEGMENT_BUDGET``) when it has them, else 30 s plus 5x the range
    (an RTX 5090 run)."""
    from jasna.ltx.camera import PLAN_CANVAS, WINDOW_FRAMES
    from jasna.ltx.windows import window_frames, window_starts

    starts = window_starts(frames, window_hop)
    real_frames = [min(WINDOW_FRAMES, frames - start) for start in starts]
    crop_megapixels = sum(real_frames) * min(PLAN_CANVAS * PLAN_CANVAS / 1e6, megapixels)
    work = Work(frames, megapixels, {512: sum(window_work(window_frames(real)) for real in real_frames)}, crop_megapixels)
    estimates = pass_estimates(load_rates(path, key), work)
    if estimates is None:
        return UNPROFILED_FIXED_SECONDS + UNPROFILED_SECONDS_PER_VIDEO_SECOND * frames / fps
    return sum(fixed + per_unit for fixed, per_unit in estimates.values())


def learned_rates(timings: dict[str, PassTiming], work: Work, known: dict[str, float]) -> dict[str, float]:
    """The rates this run measured; a pass's fixed part needs its other rates, from this run
    or else from ``known``."""
    timings = {stage: timing for stage, timing in timings.items() if stage in TIMED_PASSES}
    rates: dict[str, float] = {}
    for stage, timing in timings.items():
        for canvas, samples in warm_windows(stage, timing).items():
            rates[f"{stage}/window{canvas}"] = full_window_seconds(samples)
        window_seconds = timing.waited_seconds if stage == "compose" else sum(s for _, _, s in timing.windows)
        frame_seconds = max(0.0, timing.warm_seconds - window_seconds)
        for name, count in work.frame_units(stage, timing.warm_frames).items():
            if count:
                rates[name] = frame_seconds / count
    if "encode" in timings:
        rates.update(learned_graph_loads(timings["encode"], {**known, **rates}, known))
    for stage, timing in timings.items():
        if timing.skipped_frames:
            continue
        merged = {**known, **rates}
        units = work.units(stage)
        if all(name in merged for name in units):
            rates[f"{stage}/fixed"] = max(0.0, timing.seconds - variable_seconds(merged, stage, units))
    return rates


def _rates(samples: Samples, unit: str) -> list[str]:
    return [f"{full_window_seconds(values):.2f} s/{unit} at {canvas}" for canvas, values in sorted(samples.items())]


def run_summary(
    profile_key: str,
    timings: dict[str, PassTiming],
    work: Work,
    peak_vram_bytes: tuple[int, int | None],
    blocks: tuple[int, int] | None,
) -> list[str]:
    """Log lines for a finished run: totals and the speed profile key its rates belong to,
    then per pass its wall time and warm rates (per full window of each canvas); ``peak_vram_bytes`` is
    this process's and the LTX worker's peak, ``blocks`` is ``(resident, total)`` transformer
    blocks when denoise ran."""
    windows = ", ".join(f"{count:.4g} at {canvas}" for canvas, count in sorted(work.windows.items())) or "0"
    window_steps = timings["denoise"].units if "denoise" in timings else 0
    parent_peak, worker_peak = peak_vram_bytes
    peak = f"peak VRAM {parent_peak / 2**20:.1f} MiB"
    if worker_peak is not None:
        peak += f", LTX worker {worker_peak / 2**20:.1f} MiB"
    lines = [
        f"[timing] LTX: {sum(t.seconds for t in timings.values()):.1f}s, {work.frames} frames, "
        f"full windows {windows}, {window_steps} window-steps, {peak}",
        f"[timing] LTX profile: {profile_key}",
    ]
    for stage in SUMMARY_PASSES:
        timing = timings.get(stage)
        if timing is None:
            continue
        parts = [f"{timing.seconds:.1f}s"]
        if stage == "denoise":
            parts += _rates(_by_canvas(timing.steps), "window-step")
            if blocks is not None:
                parts.append(f"blocks {blocks[0]}/{blocks[1]} resident")
        else:
            if timing.skipped_frames:
                parts.append(f"{timing.skipped_frames} frames skipped")
            if timing.warm_seconds > 0:
                parts.append(f"{timing.warm_frames / timing.warm_seconds:.1f} frames/s")
            decode = "decode " if stage == "compose" else ""
            parts += [decode + part for part in _rates(warm_windows(stage, timing), "window")]
        lines.append(f"[timing] LTX {stage}: {', '.join(parts)}")
    return lines
