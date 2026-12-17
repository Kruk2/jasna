# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import sys
from pathlib import Path
from argparse import Namespace

import torch

from jasna.engine_paths import default_restoration_model_path
from jasna.cli_parser import batch_size_from_args, decode_backend_from_env
from jasna.benchmark.basicvsrpp_restoration import benchmark_basicvsrpp_restoration
from jasna.benchmark.detection_speed import benchmark_lada_yolo_detection_speed, benchmark_rfdetr_detection_speed
from jasna.system_requirements import check_required_executables, check_supported_gpu, gpu_check_error

BENCHMARK_VIDEO_DEFAULTS: list[Path] = [
    Path("assets/test_clip1_1080p.mp4"),
    Path("assets/test_clip1_2160p.mp4"),
]

BENCHMARKS = [
    benchmark_basicvsrpp_restoration,
    benchmark_rfdetr_detection_speed,
    benchmark_lada_yolo_detection_speed,
]


def run_benchmarks(
    *,
    device: torch.device,
    batch_size: int = 4,
    fp16: bool = True,
    benchmark_videos: list[Path],
    detection_score_threshold: float | None = None,
    restoration_model_path: Path | None = None,
    compile_basicvsrpp: bool = True,
    benchmark_filter: str | None = None,
    decode_backend: str = "auto",
) -> None:
    results: dict[str, dict[str, tuple[float, float]]] = {}
    videos_to_run = [p for p in benchmark_videos if p.resolve().exists()]

    fns = BENCHMARKS
    if benchmark_filter:
        fns = [fn for fn in fns if benchmark_filter in fn.__name__]
        if not fns:
            print(f"No benchmarks matching filter '{benchmark_filter}'. Available:")
            for fn in BENCHMARKS:
                print(f"  {fn.__name__}")
            return

    with torch.cuda.device(device):
        for benchmark_fn in fns:
            table_rows = benchmark_fn(
                device=device,
                batch_size=batch_size,
                fp16=fp16,
                benchmark_videos=videos_to_run,
                detection_score_threshold=detection_score_threshold,
                restoration_model_path=restoration_model_path,
                compile_basicvsrpp=compile_basicvsrpp,
                decode_backend=decode_backend,
            )
            if table_rows is not None:
                results[benchmark_fn.__name__.replace("benchmark_", "")] = table_rows

    _print_results_table(results, videos_to_run)


def _print_results_table(
    results: dict[str, dict[str, tuple[float, float]]],
    videos: list[Path],
) -> None:
    col_fnames = [p.name for p in videos]
    model_names = list(results.keys())
    model_width = max(len(m) for m in model_names) if model_names else 10
    model_width = max(model_width, 6)
    cell_content = "XXX.X fps (X.XXs)"
    cell_width = max(max(len(f) for f in col_fnames) if col_fnames else 0, len(cell_content))

    header = "model".ljust(model_width)
    for fname in col_fnames:
        header += f"  {fname.ljust(cell_width)}"
    print(header)

    sep = "-" * model_width
    for _ in col_fnames:
        sep += "  " + "-" * cell_width
    print(sep)

    for model in model_names:
        row = model.ljust(model_width)
        for fname in col_fnames:
            if fname in results[model]:
                median_s, fps = results[model][fname]
                cell = f"{fps:.1f} fps ({median_s:.2f}s)"
                row += f"  {cell.ljust(cell_width)}"
            else:
                row += f"  {'-'.ljust(cell_width)}"
        print(row)


def benchmark_options(args: Namespace) -> dict[str, object]:
    """The ``run_benchmarks`` arguments of the CLI's ``args``."""
    return dict(
        device=torch.device(str(args.device)),
        batch_size=batch_size_from_args(args),
        fp16=bool(args.fp16),
        benchmark_videos=[Path(p) for p in args.benchmark_video] if args.benchmark_video else BENCHMARK_VIDEO_DEFAULTS,
        detection_score_threshold=(
            None if args.detection_score_threshold is None else float(args.detection_score_threshold)
        ),
        restoration_model_path=Path(args.restoration_model_path or default_restoration_model_path("basicvsrpp")),
        compile_basicvsrpp=bool(args.compile_basicvsrpp),
        benchmark_filter=args.benchmark_filter,
        decode_backend=decode_backend_from_env(),
    )


def run_benchmark_cli(args: Namespace) -> None:
    check_required_executables()
    gpu_ok, gpu_result = check_supported_gpu(str(args.device))
    if not gpu_ok:
        print(f"Error: {gpu_check_error(gpu_result)}")
        sys.exit(1)
    run_benchmarks(**benchmark_options(args))
