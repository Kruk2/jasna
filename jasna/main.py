# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import argparse
import logging
import math
import signal
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from jasna.cli_activation import run_activation_options
from jasna.cli_downloads import ensure_dlss5_runtime, ensure_ltx_model
from jasna.cli_parser import (
    BASICVSRPP_CLIP_ARG_DESTS,
    BASICVSRPP_ONLY_ARG_DESTS,
    CLI_RESTORATION_MODELS,
    LTX_ONLY_ARG_DESTS,
    RESTORATION_ONLY_ARG_DESTS,
    batch_size_from_args,
    build_parser,
    decode_backend_from_env,
)
from jasna.engine_paths import default_restoration_model_path
from jasna.license_api import InstalledFileBlocked, LicenseCheckStopped
from jasna.media.probe import UnsupportedVideoError
from jasna.media.y4m import STDOUT_OUTPUT, VideoPipeClosedError, video_stdout
from jasna.os_utils import check_amd_amf_runtime, confirm_in_terminal, escape_unencodable_output, keep_system_awake
from jasna.system_requirements import (
    AMD_DRIVER_URL,
    AMF_LINUX_INSTALL_URL,
    LTX_MIN_LINUX_KERNEL,
    MIN_DRIVER_VERSION,
    check_ascii_install_path,
    check_gpu_driver_version,
    check_required_executables,
    check_supported_gpu,
    check_windows_nvidia_sysmem_fallback_policy,
    gpu_check_error,
    install_on_hard_disk,
    leftover_install_dll,
    nvidia_build_hint,
    old_linux_kernel_for_ltx,
    unused_nvidia_card,
)
from jasna.session_config import (
    DEFAULT_CODEC,
    SessionConfig,
    check_detection_score_threshold,
    option_problems,
)

if TYPE_CHECKING:
    from jasna.segment_job import NoMosaics, SegmentJob
    from jasna.session_factory import RestorationSession

AUTO_SEGMENTS = "auto"
"""The --segments value that restores only the scenes a scan finds mosaics in."""


def _session_config_from_args(
    args: argparse.Namespace,
    *,
    codec: str,
    encoder_vendor: str,
    encoder_settings: dict[str, object],
    detection_model_name: str,
    detection_model_path: Path,
    detection_score_threshold: float,
    restoration_model_path: Path | None,
    lut_path: str | None,
) -> SessionConfig:
    from jasna.ltx.windows import window_hop

    restoration_backend, ltx_model, ltx_previous = CLI_RESTORATION_MODELS[args.restoration_model_name]
    return SessionConfig(
        device=str(args.device),
        fp16=bool(args.fp16),
        batch_size=batch_size_from_args(args),
        detection_model_name=detection_model_name,
        detection_model_path=detection_model_path,
        detection_score_threshold=detection_score_threshold,
        max_detection_gap=int(args.max_detection_gap),
        min_detection_duration=int(args.min_detection_duration),
        scene_detection=bool(args.scene_detection),
        auto_segments=str(args.segments).strip() == AUTO_SEGMENTS,
        restoration_model_name=restoration_backend,
        restoration_model_path=restoration_model_path,
        ltx_large_canvas=bool(args.ltx_large_canvas),
        ltx_window_hop=window_hop(int(args.ltx_overlap)),
        ltx_seed=int(args.ltx_seed),
        ltx_fast=bool(args.ltx_fast),
        ltx_model=ltx_model,
        ltx_previous_models=ltx_previous,
        ltx_vae_encoder=str(args.ltx_vae_encoder),
        ltx_vae_decoder=str(args.ltx_vae_decoder),
        ltx_trial=bool(args.ltx_trial),
        ltx_auto_split_percent=args.ltx_auto_split or None,
        compile_basicvsrpp=bool(args.compile_basicvsrpp),
        max_clip_size=int(args.max_clip_size),
        temporal_overlap=int(args.temporal_overlap),
        denoise_strength=str(args.denoise).lower(),
        secondary_restoration=str(args.secondary_restoration).lower(),
        tvai_ffmpeg_path=str(args.tvai_ffmpeg_path),
        tvai_model=str(args.tvai_model),
        tvai_scale=int(args.tvai_scale),
        tvai_args=str(args.tvai_args),
        tvai_workers=int(args.tvai_workers),
        tvai_denoise=bool(args.tvai_denoise),
        decode_backend=decode_backend_from_env(),
        deinterlace=args.deinterlace,
        rtx_scale=int(args.rtx_scale),
        rtx_quality=str(args.rtx_quality).lower(),
        rtx_denoise=str(args.rtx_denoise).lower(),
        rtx_deblur=str(args.rtx_deblur).lower(),
        vr_mode=str(args.vr_mode),
        vr_projection="auto",
        codec=codec,
        encoder_vendor=encoder_vendor,
        encoder_settings=encoder_settings,
        split_encode=bool(args.split_encode),
        lut_path=lut_path,
        sharpen_strength=float(args.sharpen),
        retarget_high_fps=args.retarget_high_fps,
        frame_generation=args.frame_generation,
        upscale_model=args.upscale,
        upscale_height=int(args.upscale_height),
        upscale_strength=float(args.upscale_strength),
        upscale_rtx_quality=args.upscale_rtx_quality,
        upscale_rtx_denoise=args.upscale_rtx_denoise,
        upscale_rtx_deblur=args.upscale_rtx_deblur,
        upscale_dlss5_preset=args.upscale_dlss5_preset,
        upscale_dlss5_style=args.upscale_dlss5_style,
        upscale_dlss5_intensity=float(args.upscale_dlss5_intensity),
        fmp4=bool(args.fmp4),
        disable_progress=bool(args.no_progress),
        working_dir=Path(args.working_directory) if args.working_directory else None,
    )


@contextmanager
def _usage_errors(parser: argparse.ArgumentParser):
    try:
        yield
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


def _unused_nvidia_card(device: str) -> str | None:
    """``unused_nvidia_card`` for the GPU ``device`` the CLI runs on."""
    from jasna.session_factory import ltx_unavailable_reason

    return unused_nvidia_card(gpu_runs_ltx=ltx_unavailable_reason(device, fast=False) is None)


def _warn_of_unused_nvidia_card(card: str | None) -> None:
    if card is not None:
        print(f"Warning: {nvidia_build_hint(card)}")


def _check_system(args: argparse.Namespace) -> None:
    path_ok, path_info = check_ascii_install_path()
    if not path_ok:
        print("Error: Jasna must be installed in a path with ASCII characters only.")
        print(f"Current path: {path_info}")
        sys.exit(1)

    leftover = leftover_install_dll()
    if leftover is not None:
        print(f"Error: the Jasna folder still has files from an older version, such as {leftover}. "
              "Extract Jasna into a new, empty folder, then move the model_weights folder there.")
        sys.exit(1)

    check_required_executables()

    driver_ok, driver_info = check_gpu_driver_version()
    if driver_ok is False:
        print(f"Error: GPU driver version check failed: {driver_info}")
        if "ROCm" not in driver_info:
            print(f"Please update your NVIDIA driver to version {MIN_DRIVER_VERSION} or newer.")
        _warn_of_unused_nvidia_card(unused_nvidia_card(gpu_runs_ltx=False))
        sys.exit(1)
    if driver_ok is None:
        print(f"Warning: {driver_info}")

    gpu_ok, gpu_result = check_supported_gpu(str(args.device))
    if not gpu_ok:
        print(f"Error: {gpu_check_error(gpu_result)}")
        _warn_of_unused_nvidia_card(unused_nvidia_card(gpu_runs_ltx=False))
        sys.exit(1)
    _warn_of_unused_nvidia_card(_unused_nvidia_card(str(args.device)))

    from jasna.accelerator import is_amd_device, is_nvidia_device

    if is_amd_device():
        amf_ok, amf_info = check_amd_amf_runtime()
        if not amf_ok:
            print(f"Error: AMD's AMF video runtime is missing, so Jasna can't decode or encode video ({amf_info}).")
            if sys.platform == "win32":
                print(f"Update or reinstall your AMD graphics driver: {AMD_DRIVER_URL}")
            else:
                print(f"Install it with AMD's AMF installer: open the newest version folder at {AMF_LINUX_INSTALL_URL}, "
                      "download amf_installer_<version>.zip, unpack it and run sudo ./amf_installer_<version>.sh")
            sys.exit(1)

    if sys.platform == "win32" and is_nvidia_device():
        sysmem_ok, sysmem_info = check_windows_nvidia_sysmem_fallback_policy()
        if not sysmem_ok:
            print(f"Warning: CUDA Sysmem Fallback Policy: {sysmem_info}")

    if install_on_hard_disk():
        print("Warning: Jasna is installed on a hard disk drive (HDD), so it starts and loads models slowly. "
              "Move the Jasna folder to an SSD.")


def _configure_logging(level: int) -> None:
    logging.basicConfig(format="%(asctime)s %(name)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().setLevel(level)
    from jasna.media.ffmpeg_log import log_ffmpeg_errors
    log_ffmpeg_errors()


@contextmanager
def _warnings_shown(args: argparse.Namespace):
    """Warnings logged inside show at the default --log-level error too, as activation warnings do;
    --log-level can add more."""
    level = getattr(logging, args.log_level.upper())
    _configure_logging(min(level, logging.WARNING))
    try:
        yield
    finally:
        _configure_logging(level)


def _limit_cuda_to_device(device: str) -> str:
    """Show CUDA only ``device`` (NVIDIA builds), so Jasna and every process it starts use it as cuda:0.
    Must run before CUDA starts."""
    import torch

    from jasna.accelerator import is_nvidia_device
    from jasna.nvidia_gpus import MissingGpuError, limit_cuda_to

    resolved = torch.device(device)
    if resolved.type != "cuda" or not is_nvidia_device(resolved):
        return device
    try:
        limit_cuda_to(resolved.index or 0)
    except MissingGpuError as error:
        sys.exit(f"Error: --device {device}: {error}")
    return "cuda:0"


def _configure_runtime(args: argparse.Namespace) -> None:
    _configure_logging(getattr(logging, args.log_level.upper()))
    from jasna.bootstrap import configure_process

    configure_process()
    args.device = _limit_cuda_to_device(args.device)


def _plan_folder(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    input_dir: Path,
    output_dir: Path | None,
) -> tuple[list[Path], list[Path], Path]:
    """Validate a folder batch and return its images, videos and output folder."""
    from jasna.media.media_files import classify_folder, folder_output_path, is_media, path_collision_key

    images, videos = classify_folder(input_dir)
    if not images and not videos:
        parser.error(f"No image or video files found in folder: {input_dir}")
    if output_dir is None:
        parser.error("--output (a folder) is required when --input is a folder")
    if output_dir.exists() and not output_dir.is_dir():
        parser.error(f"--output must be a folder when --input is a folder (got existing file: {output_dir})")
    if not output_dir.exists() and is_media(output_dir):
        parser.error(f"--output must be a folder when --input is a folder; got a media filename: {output_dir}")
    inputs = [*images, *videos]
    planned_outputs: dict[str, tuple[Path, Path]] = {}
    input_keys = {path_collision_key(path) for path in inputs}
    for path in inputs:
        out_path = folder_output_path(output_dir, path, args.output_pattern)
        out_key = path_collision_key(out_path)
        if out_key in planned_outputs:
            other_input, other_output = planned_outputs[out_key]
            parser.error(
                "--output-pattern maps multiple inputs to the same output: "
                f"{other_input.name} and {path.name} -> {other_output}"
            )
        if out_key in input_keys:
            parser.error(f"--output-pattern would overwrite an input file: {out_path}")
        planned_outputs[out_key] = (path, out_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    return images, videos, output_dir


def _plan_segments(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    config: SessionConfig,
    input_video: Path,
    output_video: Path,
    *,
    codec_was_explicit: bool,
) -> "SegmentJob":
    """The job of --segments; its output keeps the input codec."""
    from jasna.media.splice import SmartRenderCompatibilityError
    from jasna.segments import parse_segments
    from jasna.segment_job import plan_segment_job, splice_source

    try:
        spliced = splice_source(config, input_video, output_video)
    except SmartRenderCompatibilityError as exc:
        parser.error(str(exc))
    if codec_was_explicit and config.codec != spliced.codec:
        parser.error(f"with --segments output codec must match input; pass --codec {spliced.codec}")
    try:
        segments = parse_segments(str(args.segments).strip(), duration=spliced.metadata.duration)
    except ValueError as exc:
        parser.error(f"invalid --segments: {exc}")
    try:
        return plan_segment_job(config, input_video, spliced, segments)
    except SmartRenderCompatibilityError as exc:
        parser.error(str(exc))


def _restore_images(args: argparse.Namespace, jobs: list[tuple[Path, Path]], *, folder_total: int | None) -> None:
    """Restore each ``(input, output)`` still image with one model load; a folder batch
    (``folder_total`` inputs, its images first) prints its progress."""
    import torch

    from jasna.engine_paths import SD15_DIR
    from jasna.image_restore import ImageRestoreOptions, restore_image_file
    from jasna.mosaic.detection_registry import resolve_detection_model
    from jasna.restorer.sd15_download import ensure_sd15_bundle
    from jasna.session_factory import build_image_session

    ensure_sd15_bundle(SD15_DIR)
    detection_model_name, detection_model_path, score_threshold = resolve_detection_model(
        str(args.detection_model), str(args.detection_model_path), args.detection_score_threshold
    )
    options = ImageRestoreOptions(
        steps=int(args.sd15_steps),
        strength=float(args.sd15_strength),
        seed=int(args.sd15_seed),
        variants=int(args.sd15_variants),
        freeu=bool(args.sd15_freeu),
    )
    session = build_image_session(
        detection_model_name,
        detection_model_path,
        device=torch.device(str(args.device)),
        batch_size=batch_size_from_args(args),
        fp16=bool(args.fp16),
        score_threshold=score_threshold,
        log_callback=None,
    )
    try:
        for index, (input_path, output_base) in enumerate(jobs, start=1):
            if folder_total is not None:
                print(f"[{index}/{folder_total}] Processing {input_path.name} -> {output_base.name}")
            for path in restore_image_file(session, options, input_path, output_base):
                logging.getLogger(__name__).info("Wrote %s", path)
    finally:
        session.close()


def _run_streaming(args: argparse.Namespace, jobs: "_VideoJobs", input_video: Path | None) -> None:
    from jasna.streaming import HlsStreamingServer, reachable_from_other_devices
    from jasna.streaming_pipeline import run_streaming

    hls_server = HlsStreamingServer(
        segment_duration=float(args.stream_segment_duration),
        host=str(args.stream_host),
        port=int(args.stream_port),
    )
    print(f"HLS stream: {hls_server.start()}")
    print(f"Browser:    {hls_server.page_url}")
    if reachable_from_other_devices(hls_server.host):
        print(
            "Warning:    other devices on your network can open this player without a password. "
            "To allow only this PC, start with --stream-host 127.0.0.1"
        )
    if not args.no_browser:
        import webbrowser
        webbrowser.open(hls_server.page_url)
    try:
        if input_video is not None:
            run_streaming(jobs.pipeline(input_video, input_video, None, another_follows=False), hls_server)
            return
        while True:
            video_path = hls_server.wait_for_video()
            try:
                run_streaming(jobs.pipeline(video_path, video_path, None, another_follows=False), hls_server)
            except UnsupportedVideoError as e:
                print(f"Error: {e}")
            hls_server.unload_video()
    except KeyboardInterrupt:
        print("Streaming stopped")
    finally:
        hls_server.stop()


def _run_videos(
    args: argparse.Namespace,
    jobs: "_VideoJobs",
    videos: list[Path],
    output_path_for,
    *,
    in_folder: bool,
    first_index: int,
    total: int,
) -> bool:
    """Process videos one by one; returns False when a video or its command failed in a folder batch."""
    from jasna.job_resume import ResumeMismatchError, run_with_resume_prompt
    from jasna.pipeline import NoFramesWrittenError
    from jasna.post_export_action import PostExportVideoCommandError, run_post_export_video_command
    from jasna.segment_job import NoMosaics

    post_export_video_command = str(args.post_export_video_command).strip()
    every_video_succeeded = True
    for i, vid in enumerate(videos, start=first_index):
        out_path = output_path_for(vid)
        another_follows = vid is not videos[-1]
        if in_folder:
            print(f"[{i}/{total}] Processing {vid.name} -> {out_path.name}")
        try:
            segment_job = jobs.plan(vid, out_path)
            if isinstance(segment_job, NoMosaics):
                print(f"Skipped {vid.name}: no mosaics found")
                continue
            run_with_resume_prompt(
                lambda: jobs.pipeline(vid, out_path, segment_job, another_follows=another_follows).run(),
                _ask_to_replace_progress,
            )
        except ResumeMismatchError as e:
            every_video_succeeded = False
            print(f"Error processing {vid.name}: {e}. Run jasna in a terminal to replace it, or delete that folder.")
            if not in_folder:
                sys.exit(1)
            continue
        except (UnsupportedVideoError, NoFramesWrittenError) as e:
            every_video_succeeded = False
            print(f"Error processing {vid.name}: {e}")
            if not in_folder:
                sys.exit(1)
            continue
        if not post_export_video_command:
            continue
        print(f"Running post-export command for {out_path.name}")
        try:
            run_post_export_video_command(post_export_video_command, vid, out_path, lambda: False)
        except PostExportVideoCommandError as e:
            print(f"Error post-processing {vid.name}: {e}")
            if not in_folder:
                sys.exit(1)
            every_video_succeeded = False
    return every_video_succeeded


def _ask_to_replace_progress(error) -> bool:
    """Without a terminal to ask in, saved progress is kept."""
    return confirm_in_terminal(f"{error}\nReplace saved progress and start over? [y/N]: ") is True


def _reject_options_of_other_restoration_backend(
    parser: argparse.ArgumentParser, args: argparse.Namespace, restoration_backend: str, *, routing: bool
) -> None:
    ltx_names = [name for name, (backend, *_ltx) in CLI_RESTORATION_MODELS.items() if backend == "ltx"]
    ltx_only = (LTX_ONLY_ARG_DESTS, f"{', '.join(ltx_names[:-1])} or {ltx_names[-1]}")
    basicvsrpp_only = (BASICVSRPP_ONLY_ARG_DESTS, "basicvsrpp or --ltx-auto-split")
    basicvsrpp_clips = (BASICVSRPP_CLIP_ARG_DESTS, "basicvsrpp")
    restoration_only = (RESTORATION_ONLY_ARG_DESTS, "basicvsrpp or an LTX model")
    foreign = {
        "basicvsrpp": [ltx_only],
        "ltx": [] if routing else [basicvsrpp_only],  # routing runs BasicVSR++ on smaller mosaics
        "none": [ltx_only, basicvsrpp_clips, basicvsrpp_only, restoration_only],
    }[restoration_backend]
    for foreign_dests, needed in foreign:
        _reject_given_options(parser, args, foreign_dests, f"needs --restoration-model-name {needed}")
    if restoration_backend == "ltx":
        for dest in BASICVSRPP_CLIP_ARG_DESTS:
            if getattr(args, dest) != parser.get_default(dest):
                print(f"Warning: --{dest.replace('_', '-')} has no effect with an LTX model", file=sys.stderr)


def _reject_given_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace, dests: tuple[str, ...], problem: str
) -> None:
    """A usage error ``--option problem`` for the first of ``dests`` given on the command line."""
    for dest in dests:
        if getattr(args, dest) != parser.get_default(dest):
            parser.error(f"--{dest.replace('_', '-')} {problem}")


_NEEDS_A_FILE_OUTPUT = (
    "stream", "segments", "fmp4", "codec", "video_encoder", "cq", "encoder_settings", "split_encode",
    "post_export_video_command",
)
"""Options that need a video file; Y4M to stdout is raw video without a container."""

_RESTORES_VIDEO = (
    "stream", "segments", "ltx_auto_split", "restoration_model_name", "upscale", "frame_generation", "codec",
    "video_encoder", "cq", "encoder_settings", "split_encode", "lut", "sharpen", "fmp4",
    "post_export_video_command",
)
"""Options of a restoration, which ``--scan-output`` does not run."""


_OPTION_PROBLEMS = {
    "ranges_need_restoration_model":
        "--segments needs a restoration model; --restoration-model-name none changes the whole video",
    "ranges_with_streaming": "--segments cannot be combined with --stream",
    "ranges_with_upscale": "--upscale cannot be combined with --segments",
    "ranges_with_frame_generation": "--frame-generation cannot be combined with --segments",
    "ranges_with_fmp4": "--fmp4 cannot be combined with --segments",
    "streaming_without_restoration_model": "--restoration-model-name none does not support --stream",
    "streaming_with_ltx": "--restoration-model-name {model} does not support --stream",
    "streaming_with_retarget": "--retarget-high-fps on is only supported for offline exports",
    "streaming_with_fmp4": "--fmp4 is only supported for offline exports",
    "streaming_with_frame_generation": "--frame-generation is only supported for offline exports",
    "streaming_with_upscale": "--upscale is only supported for offline exports",
    "secondary_without_restoration_model":
        "--secondary-restoration needs --restoration-model-name basicvsrpp or an LTX model",
    "ltx_secondary": "--restoration-model-name {model} does not support --secondary-restoration {secondary}",
    "denoise_without_restoration_model": "--denoise needs --restoration-model-name basicvsrpp or an LTX model",
    "ltx_denoise": "--restoration-model-name {model} supports --denoise only with --ltx-auto-split",
    "tvai_denoise_without_tvai": "--tvai-denoise needs --secondary-restoration tvai",
}
"""Each ``session_config.option_problems`` rule in the words of the command line."""


@dataclass(frozen=True)
class _CliPaths:
    input: Path | None
    output: Path | None
    lut: str | None
    input_is_image: bool
    input_is_dir: bool


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> _CliPaths:
    """Option checks that need no GPU or runtime setup; each mistake is a usage error."""
    scanning = args.scan_output is not None
    if args.scan_interval is not None:
        if not scanning:
            parser.error("--scan-interval needs --scan-output")
        if not math.isfinite(args.scan_interval) or args.scan_interval < 0:
            parser.error("--scan-interval must be a finite number of seconds, zero or greater")
    if scanning:
        if args.output is not None:
            parser.error("--scan-output only scans and writes no video; leave out --output")
        _reject_given_options(parser, args, _RESTORES_VIDEO, "does not work with --scan-output, which only scans")
    is_streaming = bool(args.stream)
    if is_streaming:
        _reject_given_options(
            parser, args, ("codec", "video_encoder", "cq", "encoder_settings"), "is only supported for offline exports"
        )
    if args.upscale == "dlss5" and sys.platform != "win32":
        from jasna.upscale.dlss5 import DLSS5_NEEDS_WINDOWS

        parser.error(DLSS5_NEEDS_WINDOWS)
    from jasna.post_export_action import validate_post_export_action
    with _usage_errors(parser):
        validate_post_export_action(str(args.post_export_action), str(args.post_export_command))
    if args.input is None and not is_streaming:
        parser.error("--input is required when not using --benchmark or --stream")
    if args.output is None and not is_streaming and not scanning:
        parser.error("--output is required when not using --benchmark or --stream")

    input_video = Path(args.input) if args.input else None
    if input_video is not None and not input_video.exists():
        parser.error(f"input not found: {input_video}")
    output_video = Path(args.output) if args.output else (input_video.with_stem(input_video.stem + "_out") if input_video else None)
    lut_arg = str(args.lut).strip()
    if lut_arg and not Path(lut_arg).exists():
        parser.error(f"--lut file not found: {lut_arg}")
    if args.detection_score_threshold is not None:
        with _usage_errors(parser):
            check_detection_score_threshold(args.detection_score_threshold)

    from jasna.media.media_files import is_image, path_collision_key
    input_is_image = input_video is not None and is_image(input_video)
    input_is_dir = input_video is not None and input_video.is_dir()
    if output_video == STDOUT_OUTPUT:
        if input_is_image or input_is_dir:
            parser.error("--output - writes one video to stdout; --input must be a video file")
        _reject_given_options(parser, args, _NEEDS_A_FILE_OUTPUT, "needs a video file; it does not work with --output -")
    if scanning:
        if input_is_image:
            parser.error("--scan-output scans videos; --input must be a video or a folder")
        if not input_is_dir and path_collision_key(Path(args.scan_output)) == path_collision_key(input_video):
            parser.error("--scan-output must not be the --input file")
    if (
        input_video is not None and output_video is not None and not input_is_dir
        and path_collision_key(output_video) == path_collision_key(input_video)
    ):
        parser.error("--output must not be the --input file")
    segments_spec = str(args.segments).strip()
    routing = args.ltx_auto_split != 0
    if not 0 <= args.ltx_auto_split <= 100:
        parser.error("--ltx-auto-split must be a percentage from 0 to 100; 0 turns it off")
    if segments_spec == AUTO_SEGMENTS:
        if input_is_image:
            parser.error("--segments auto needs a video or a folder input, not an image")
    elif segments_spec:
        if input_is_image:
            parser.error("--segments requires a single video input, not an image")
        if input_is_dir:
            parser.error("--segments requires a single video input, not a folder")
    if is_streaming and input_is_dir:
        parser.error("--stream does not support folder input")
    if is_streaming and input_is_image:
        parser.error("Image input does not support --stream")

    restoration_backend = CLI_RESTORATION_MODELS[args.restoration_model_name][0]
    if not input_is_image:
        for problem in option_problems(
            restoration_model=restoration_backend,
            routing=routing,
            secondary_restoration=args.secondary_restoration,
            denoise_strength=args.denoise,
            tvai_denoise=args.tvai_denoise,
            upscale_model=args.upscale,
            frame_generation=args.frame_generation,
            fmp4=args.fmp4,
            retarget_high_fps=args.retarget_high_fps,
            has_ranges=bool(segments_spec),
            streaming=is_streaming,
        ):
            parser.error(_OPTION_PROBLEMS[problem.key].format(
                model=args.restoration_model_name, secondary=args.secondary_restoration
            ))
        if restoration_backend == "ltx" and (kernel := old_linux_kernel_for_ltx()) is not None:
            minimum = ".".join(map(str, LTX_MIN_LINUX_KERNEL))
            parser.error(f"LTX needs Linux kernel {minimum} or newer; this system runs {kernel}. "
                         "Update the system to use LTX.")
        _reject_options_of_other_restoration_backend(parser, args, restoration_backend, routing=routing)

    return _CliPaths(input_video, output_video, lut_arg or None, input_is_image, input_is_dir)


def _detection_model(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[str, Path, float]:
    """The detection model's name, weights and score threshold; a missing model is a usage error."""
    from jasna.mosaic.detection_registry import (
        coerce_detection_model_name,
        discover_available_detection_models,
        resolve_detection_model,
    )

    with _usage_errors(parser):
        if not str(args.detection_model_path).strip():
            available = discover_available_detection_models()
            requested = coerce_detection_model_name(str(args.detection_model))
            if available and requested not in available:
                print(f"Warning: detection model '{requested}' not found in model_weights/. Available: {', '.join(available)}")
        return resolve_detection_model(
            str(args.detection_model), str(args.detection_model_path), args.detection_score_threshold
        )


def _scan_videos(parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths) -> None:
    """--scan-output: write each video's mosaic scan as JSON; nothing is restored."""
    import json

    import torch

    from jasna import __version__
    from jasna.accelerator import AcceleratorVendor, device_context
    from jasna.media.media_files import classify_folder
    from jasna.media.probe import restoration_metadata
    from jasna.mosaic_scan import scan_report
    from jasna.session_factory import RestorationSession, scan_video

    scan_output = Path(args.scan_output)
    interval = args.scan_interval if args.scan_interval is not None else 1.0
    if paths.input_is_dir:
        videos = classify_folder(paths.input)[1]
        if not videos:
            parser.error(f"No video files found in folder: {paths.input}")
        if scan_output.is_file():
            parser.error(f"--scan-output must be a folder when --input is a folder (got existing file: {scan_output})")
        scan_output.mkdir(parents=True, exist_ok=True)
        jobs = [(video, scan_output / f"{video.name}.scan.json") for video in videos]
    else:
        jobs = [(paths.input, scan_output)]
    detection_model_name, detection_model_path, detection_score_threshold = _detection_model(parser, args)
    with _usage_errors(parser):
        config = _session_config_from_args(
            args,
            codec=DEFAULT_CODEC,
            encoder_vendor=AcceleratorVendor.CPU,
            encoder_settings={},
            detection_model_name=detection_model_name,
            detection_model_path=detection_model_path,
            detection_score_threshold=detection_score_threshold,
            restoration_model_path=default_restoration_model_path("basicvsrpp"),
            lut_path=None,
        )
    with device_context(config.device):
        session = RestorationSession(device=torch.device(config.device), restoration_pipeline=None, log_callback=None)
        try:
            for index, (video, report_path) in enumerate(jobs, start=1):
                if paths.input_is_dir:
                    print(f"[{index}/{len(jobs)}] Scanning {video.name} -> {report_path.name}")
                try:
                    metadata = restoration_metadata(str(video), config.deinterlace)
                    samples = scan_video(
                        config, session, video, metadata, interval=interval, on_progress=lambda _fraction: None
                    )
                except UnsupportedVideoError as e:
                    print(f"Error processing {video.name}: {e}")
                    if not paths.input_is_dir:
                        sys.exit(1)
                    continue
                report = scan_report(
                    samples,
                    metadata,
                    version=__version__,
                    input_path=str(video),
                    detection_model=config.detection_model_name,
                    threshold=config.detection_score_threshold,
                )
                report_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
        finally:
            session.close()


def _stop_like_ctrl_c(signum, frame) -> None:
    raise KeyboardInterrupt


def stop_on_termination_signals() -> None:
    """SIGTERM, and on Windows Ctrl+Break (the only signal a parent can send a console process group), stop Jasna
    like Ctrl+C, so exit handlers still release resources."""
    signal.signal(signal.SIGTERM, _stop_like_ctrl_c)
    if sys.platform == "win32":
        signal.signal(signal.SIGBREAK, _stop_like_ctrl_c)


def main() -> None:
    stop_on_termination_signals()
    try:
        _main()
    except KeyboardInterrupt:
        print("Stopped")
        sys.exit(130)
    except (LicenseCheckStopped, VideoPipeClosedError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
    except InstalledFileBlocked as exc:
        from jasna.locales import t

        print(t("ltx_file_blocked", path=exc.path), file=sys.stderr)
        sys.exit(1)


def _send_video_to_stdout(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """With ``--output -`` stdout carries the video, so every later message goes to stderr."""
    if args.output is None or Path(args.output) != STDOUT_OUTPUT:
        return
    if sys.stdout.isatty():
        parser.error("--output - writes video for another program; pipe it, e.g. | x265 --y4m - -o out.hevc")
    video_stdout()


def _run_command_without_a_job(parser: argparse.ArgumentParser, args: argparse.Namespace) -> bool:
    """Run --update, a license option or --benchmark; False when ``args`` ask for none of them."""
    if args.update:
        from jasna.cli_update import run_update

        run_update()
        return True
    if run_activation_options(parser, args, _configure_logging):
        return True
    if args.benchmark:
        from jasna.benchmark import run_benchmark_cli

        _configure_runtime(args)
        run_benchmark_cli(args)
        return True
    return False


def _run_post_export_action(args: argparse.Namespace) -> None:
    from jasna.post_export_action import run_post_export_action_safely

    run_post_export_action_safely(
        str(args.post_export_action),
        str(args.post_export_command),
        lambda message: print(f"Warning: {message}"),
    )


def _require_frame_generation_gpu(parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths) -> None:
    if args.frame_generation == "none" or paths.input_is_image:
        return
    from jasna.accelerator import supports_frame_generation
    from jasna.session_factory import FRAME_GENERATION_NEEDS_RTX_40

    if not supports_frame_generation(args.device):
        parser.error(FRAME_GENERATION_NEEDS_RTX_40)


def _video_job_config(parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths) -> SessionConfig:
    """The config of a video job; a missing model or a wrong encoder option is a usage error."""
    from jasna.accelerator import AcceleratorVendor
    from jasna.media.video_encoder import log_cpu_fallback, resolve_job_encoder

    restoration_backend = CLI_RESTORATION_MODELS[args.restoration_model_name][0]
    detection_model_name, detection_model_path, detection_score_threshold = _detection_model(parser, args)
    restoration_model_path = None if restoration_backend == "none" else Path(
        args.restoration_model_path or default_restoration_model_path(restoration_backend)
    )
    if restoration_backend == "basicvsrpp" and not restoration_model_path.exists():
        parser.error(f"restoration model not found: {restoration_model_path}")

    codec = DEFAULT_CODEC if args.codec is None else args.codec
    with _usage_errors(parser):
        if paths.output == STDOUT_OUTPUT:
            encoder_vendor, encoder_settings = AcceleratorVendor.CPU, {}
        else:
            encoder_vendor, encoder_settings = resolve_job_encoder(
                str(args.encoder_settings),
                cq=args.cq,
                codec=codec,
                choice=args.video_encoder,
                device=str(args.device),
            )
            with _warnings_shown(args):
                log_cpu_fallback(
                    str(args.encoder_settings), codec=codec, choice=args.video_encoder, device=str(args.device)
                )
        return _session_config_from_args(
            args,
            codec=codec,
            encoder_vendor=encoder_vendor,
            encoder_settings=encoder_settings,
            detection_model_name=detection_model_name,
            detection_model_path=detection_model_path,
            detection_score_threshold=detection_score_threshold,
            restoration_model_path=restoration_model_path,
            lut_path=paths.lut,
        )


def _plan_video_job(
    parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths
) -> tuple[SessionConfig, "SegmentJob | None"]:
    """The config of the video job of ``args`` and, with --segments ranges, the job of its ranges."""
    config = _video_job_config(parser, args, paths)
    if str(args.segments).strip() in ("", AUTO_SEGMENTS):
        return config, None
    return config, _plan_segments(
        parser, args, config, paths.input, paths.output, codec_was_explicit=args.codec is not None
    )


@dataclass(frozen=True)
class _VideoJobs:
    """The video jobs of one run, on its loaded models: ``segment_job`` is the job of --segments
    ranges, None for whole videos and for --segments auto, which plans each video by itself."""

    args: argparse.Namespace
    config: SessionConfig
    session: "RestorationSession"
    segment_job: "SegmentJob | None"

    def plan(self, video: Path, output: Path) -> "SegmentJob | NoMosaics | None":
        """The ranges job of ``video`` (None: the whole video is restored)."""
        from jasna.segment_job import WholeVideo
        from jasna.session_factory import find_mosaic_segments

        if not self.config.auto_segments:
            return self.segment_job
        with _warnings_shown(self.args):
            found = find_mosaic_segments(self.config, self.session, video, output, on_progress=lambda *_progress: None)
        return None if isinstance(found, WholeVideo) else found

    def pipeline(self, video: Path, output: Path, segment_job: "SegmentJob | None", *, another_follows: bool):
        from jasna.session_factory import build_job_pipeline

        return build_job_pipeline(
            self.config, self.session, video, output, segment_job,
            progress_callback=None, keeps_ltx_worker=lambda: another_follows, streaming=bool(self.args.stream),
        )


@contextmanager
def _video_pipelines(parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths):
    """Plan the video job of ``args``, download what it needs and load its models once; yields its
    ``_VideoJobs``. A video that cannot be opened ends the run with exit code 1."""
    from jasna.accelerator import device_context
    from jasna.session_factory import build_restoration_session, capability_problems

    config, segment_job = _plan_video_job(parser, args, paths)
    ensure_ltx_model(config, segment_job.splice_plan.segments if segment_job is not None else None)
    ensure_dlss5_runtime(config)
    for reason in capability_problems(config):
        parser.error(reason)
    with device_context(config.device):
        session = build_restoration_session(config, log_callback=None)
        try:
            yield _VideoJobs(args, config, session, segment_job)
        except UnsupportedVideoError as e:
            print(f"Error: {e}")
            sys.exit(1)
        finally:
            session.close()


def _restore_videos(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    paths: _CliPaths,
    videos: list[Path],
    output_path_for,
    *,
    in_folder: bool,
    first_index: int,
    total: int,
) -> None:
    """Restore ``videos`` with one model load, then run the post-export action; exits 1 when a video failed."""
    with _video_pipelines(parser, args, paths) as jobs:
        every_video_succeeded = _run_videos(
            args, jobs, videos, output_path_for, in_folder=in_folder, first_index=first_index, total=total
        )
        _run_post_export_action(args)
        if not every_video_succeeded:
            sys.exit(1)


def _restore_folder(parser: argparse.ArgumentParser, args: argparse.Namespace, paths: _CliPaths) -> None:
    """Restore the images of the input folder, then its videos."""
    from jasna.media.media_files import folder_output_path

    images, videos, output_dir = _plan_folder(parser, args, paths.input, paths.output)

    def output_path_for(path: Path) -> Path:
        return folder_output_path(output_dir, path, args.output_pattern)

    total = len(images) + len(videos)
    if images:
        _restore_images(args, [(image, output_path_for(image)) for image in images], folder_total=total)
    if not videos:
        _run_post_export_action(args)
        return
    _restore_videos(
        parser, args, paths, videos, output_path_for, in_folder=True, first_index=len(images) + 1, total=total
    )


def _main() -> None:
    escape_unencodable_output(sys.stdout, sys.stderr)
    parser = build_parser()
    args = parser.parse_args()
    _send_video_to_stdout(parser, args)
    if _run_command_without_a_job(parser, args):
        return

    from jasna.cli_update import show_update_notice
    from jasna.license_status import start_pc_license_refresh

    start_pc_license_refresh()
    show_update_notice()

    paths = _validate_args(parser, args)
    _configure_runtime(args)
    _check_system(args)
    _require_frame_generation_gpu(parser, args, paths)

    with keep_system_awake():
        if args.scan_output is not None:
            _scan_videos(parser, args, paths)
            _run_post_export_action(args)
        elif paths.input_is_dir:
            _restore_folder(parser, args, paths)
        elif paths.input_is_image:
            _restore_images(args, [(paths.input, paths.output)], folder_total=None)
            _run_post_export_action(args)
        elif args.stream:
            with _video_pipelines(parser, args, paths) as jobs:
                _run_streaming(args, jobs, paths.input)
        else:
            _restore_videos(
                parser, args, paths, [paths.input], lambda _video: paths.output, in_folder=False, first_index=1, total=1
            )


if __name__ == "__main__":
    main()
