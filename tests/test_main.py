# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import logging
import os
import re
import signal
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from conftest import requires_gpu
from factories import (
    BrightnessDetector,
    cli_args,
    cli_environment,
    cli_image_models,
    cli_video_job,
    run_cli,
    write_scene_source,
    write_test_image,
)
from jasna.cli_parser import batch_size_from_args, build_parser
from jasna.main import _limit_cuda_to_device, stop_on_termination_signals
from jasna.media.probe import UnsupportedVideoError
from jasna.pipeline import NoFramesWrittenError
from jasna.post_export_action import PostExportVideoCommandError

pytestmark = pytest.mark.usefixtures("nvidia_vendor")


def _config(tmp_path, *extra):
    return cli_video_job(cli_args(tmp_path, *extra))[0]


def _model_args(tmp_path) -> list[str]:
    """Only the model paths, for runs without an input and output (streaming, folders)."""
    return cli_args(tmp_path)[4:]


def _folder_args(tmp_path, names, *extra, output=None) -> list[str]:
    folder = tmp_path / "in"
    folder.mkdir()
    for name in names:
        (folder / name).touch()
    return ["--input", str(folder), "--output", str(output or tmp_path / "out"), *_model_args(tmp_path), *extra]


def test_amd_build_keeps_the_device_index(monkeypatch):
    import torch

    monkeypatch.setattr(torch.version, "hip", "7.15.26333")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    assert _limit_cuda_to_device("cuda:1") == "cuda:1"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_benchmark_flag_runs_the_benchmark_instead_of_a_job():
    with patch("jasna.benchmark.run_benchmark_cli") as benchmark:
        pipeline_cls = run_cli(["--benchmark"])
    benchmark.assert_called_once()
    pipeline_cls.assert_not_called()


@pytest.fixture
def rocm_process_env(monkeypatch):
    """A ROCm torch whose process environment starts without Jasna's ROCm defaults; returns a
    reader of the MIOpen find mode."""
    import torch

    monkeypatch.setattr(torch.version, "hip", "7.15.26333")
    monkeypatch.setattr(torch.backends.cuda, "enable_flash_sdp", lambda on: None)
    monkeypatch.setattr(torch.backends.cuda, "enable_mem_efficient_sdp", lambda on: None)
    for name in ("MIOPEN_FIND_MODE", "MIOPEN_DEBUG_CONV_GEMM", "MIOPEN_DEBUG_CONV_DIRECT_NAIVE_CONV_FWD",
                 "PYTORCH_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL",
                 "PYTORCH_MIOPEN_SUGGEST_NHWC"):
        monkeypatch.delenv(name, raising=False)
    return lambda: os.environ.get("MIOPEN_FIND_MODE")


def test_benchmark_runs_with_the_process_setup_of_a_job(rocm_process_env):
    find_modes = []
    with patch("jasna.benchmark.run_benchmark_cli", side_effect=lambda _args: find_modes.append(rocm_process_env())):
        run_cli(["--benchmark"])
    assert find_modes == ["HYBRID"]


def test_the_gpu_check_runs_after_the_process_setup(tmp_path, rocm_process_env):
    find_modes = []

    def check_gpu(_device):
        find_modes.append(rocm_process_env())
        raise RuntimeError("stop after the GPU check")

    with patch("jasna.main.check_amd_amf_runtime", return_value=(True, "AMF")), pytest.raises(RuntimeError, match="stop"):
        with cli_environment(), patch("jasna.main.check_supported_gpu", side_effect=check_gpu):
            with patch.object(sys, "argv", ["jasna", *cli_args(tmp_path)]):
                from jasna.main import main

                main()
    assert find_modes == ["HYBRID"]


def test_a_video_job_runs_the_pipeline_and_not_the_stream(tmp_path):
    with patch("jasna.streaming_pipeline.run_streaming") as run_streaming:
        pipeline_cls = run_cli(cli_args(tmp_path))
    pipeline_cls.return_value.run.assert_called_once()
    run_streaming.assert_not_called()


def test_post_export_video_command_runs_after_output_closes(tmp_path):
    events: list[str] = []
    pipeline = MagicMock()
    pipeline.run.side_effect = lambda: events.append("run")
    argv = cli_args(tmp_path, "--post-export-video-command", "remux {output}")

    with patch(
        "jasna.post_export_action.run_post_export_video_command",
        side_effect=lambda *_args: events.append("command"),
    ) as command:
        run_cli(argv, pipeline=pipeline)

    assert events == ["run", "command"]
    assert command.call_args.args[:3] == ("remux {output}", tmp_path / "in.mp4", tmp_path / "out.mkv")


@pytest.mark.parametrize(
    ("args", "threshold"),
    [([], 0.35), (["--detection-model", "rfdetr-v6-large"], 0.40), (["--detection-score-threshold", "0.5"], 0.5)],
    ids=["fast-model", "large-model", "explicit"],
)
def test_detection_threshold_defaults_to_the_models_recommendation(tmp_path, args, threshold):
    assert _config(tmp_path, *args).detection_score_threshold == threshold


@pytest.mark.parametrize(
    ("available", "model", "warns"),
    [
        (["rfdetr-v3"], [], True),
        (["rfdetr-v6"], [], False),
        (["rfdetr-v5", "zelefans-vr-yolo-v2"], ["--detection-model", "zelefans-vr-yolo-v2"], False),
    ],
    ids=["missing", "available", "bundled"],
)
def test_cli_warns_only_when_the_chosen_detection_model_is_missing(tmp_path, capsys, available, model, warns):
    weights = tmp_path / "weights.onnx"
    weights.touch()
    argv = cli_args(tmp_path)[:6] + model

    with (
        patch("jasna.mosaic.detection_registry.discover_available_detection_models", return_value=available),
        patch("jasna.mosaic.detection_registry.require_detection_model_weights", return_value=weights),
    ):
        run_cli(argv)

    assert ("not found in model_weights" in capsys.readouterr().out) is warns


@pytest.mark.parametrize(
    ("args", "changed"),
    [
        (["--denoise", "high"], {"denoise_strength": "high"}),
        (["--no-compile-basicvsrpp"], {"compile_basicvsrpp": False}),
        (["--codec", "AV1"], {"codec": "av1", "encoder_settings": {"cq": 35}}),
        (["--upscale", "span", "--upscale-height", "1200"], {"upscale_model": "span", "upscale_height": 1200}),
        (["--output", "-"], {"encoder_vendor": "cpu", "encoder_settings": {}}),
        (["--split-encode"], {"split_encode": True}),
        (["--restoration-model-name", "ltx"], {"restoration_model_name": "ltx"}),
        (["--restoration-model-name", "ltx", "--ltx-auto-split", "0"],
         {"restoration_model_name": "ltx", "ltx_auto_split_percent": None}),
        (["--restoration-model-name", "ltx", "--secondary-restoration", "rtx-super-res"],
         {"restoration_model_name": "ltx", "secondary_restoration": "rtx-super-res"}),
        (["--restoration-model-name", "ltx", "--ltx-auto-split", "10", "--fmp4", "--secondary-restoration",
          "rtx-super-res", "--denoise", "low", "--no-compile-basicvsrpp"],
         {"restoration_model_name": "ltx", "ltx_auto_split_percent": 10.0, "fmp4": True,
          "secondary_restoration": "rtx-super-res", "denoise_strength": "low", "compile_basicvsrpp": False}),
    ],
    ids=["denoise", "no-compile", "codec-any-case", "upscale-height", "stdout", "split-encode", "ltx",
         "ltx-auto-split-off", "ltx-secondary", "ltx-auto-split"],
)
def test_options_change_only_their_own_settings_of_the_job(tmp_path, args, changed):
    default, job = _config(tmp_path), _config(tmp_path, *args)

    assert {
        field.name: getattr(job, field.name) for field in fields(job)
        if getattr(job, field.name) != getattr(default, field.name)
    } == changed


@pytest.mark.parametrize(
    ("args", "encoder_settings"),
    [
        ([], {"cq": 28}),
        (["--codec", "h264"], {"cq": 25}),
        (["--codec", "av1"], {"cq": 35}),
        (["--codec", "h264", "--cq", "31"], {"cq": 31}),
        (["--encoder-settings", "cq=22,rc-lookahead=32"], {"cq": 22, "rc-lookahead": 32}),
    ],
    ids=["hevc-default", "h264-default", "av1-default", "direct-cq", "advanced"],
)
def test_encoder_settings_default_per_codec_and_parse_typed_values(tmp_path, args, encoder_settings):
    assert _config(tmp_path, *args).encoder_settings == encoder_settings


@pytest.mark.parametrize(("codec", "name"), [("ffv1", "FFV1"), ("prores", "ProRes")])
def test_codecs_for_editing_run_on_the_cpu_without_a_cq(tmp_path, capsys, codec, name):
    config = _config(tmp_path, "--codec", codec)

    assert (config.encoder_vendor, config.encoder_settings) == ("cpu", {})
    with pytest.raises(SystemExit):
        _config(tmp_path, "--codec", codec, "--cq", "20")
    assert f"{name} has a fixed quality and takes no CQ" in capsys.readouterr().err


def test_cpu_video_encoder_reaches_the_job_with_its_own_crf_default(tmp_path):
    config = _config(tmp_path, "--video-encoder", "cpu")

    assert (config.encoder_vendor, config.encoder_settings) == ("cpu", {"cq": 22})


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--cq", "28", "--encoder-settings", "cq=22"], "quality setting already sets the CQ; remove cq"),
        (["--codec", "h264", "--cq", "52"], r"h264.*1\.\.51"),
    ],
)
def test_cq_conflicts_and_range_are_usage_errors(tmp_path, capsys, args, error):
    with pytest.raises(SystemExit):
        run_cli(cli_args(tmp_path, *args))
    assert re.search(error, capsys.readouterr().err)


@pytest.mark.parametrize(
    ("argv", "error"),
    [
        (["--output", "out.mp4"], "--input is required when not using --benchmark or --stream"),
        (["--input", "."], "--output is required when not using --benchmark or --stream"),
    ],
)
def test_a_video_job_needs_input_and_output(capsys, argv, error):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(argv)
    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err


def test_log_level_sets_the_logging_level(tmp_path):
    from jasna.main import main

    with cli_environment(), patch("sys.argv", ["jasna", *cli_args(tmp_path, "--log-level", "debug")]):
        main()
        assert logging.getLogger().level == logging.DEBUG


@pytest.mark.parametrize("failure", [None, RuntimeError("boom")])
def test_the_session_is_closed_after_the_job(tmp_path, failure):
    pipeline = MagicMock()
    pipeline.run.side_effect = failure
    with (
        patch("jasna.session_factory.RestorationSession.close") as close,
        pytest.raises(RuntimeError, match="boom") if failure else nullcontext(),
    ):
        run_cli(cli_args(tmp_path), pipeline=pipeline)
    close.assert_called_once()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (UnsupportedVideoError("yuv422 unsupported"), "yuv422 unsupported"),
        (NoFramesWrittenError(), "No video frames could be read from the input"),
    ],
    ids=["unsupported", "no-frames"],
)
def test_a_video_that_cannot_be_restored_exits_1_with_its_reason(tmp_path, capsys, error, reason):
    pipeline = MagicMock()
    pipeline.run.side_effect = error

    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path), pipeline=pipeline)

    assert exit_info.value.code == 1
    assert f"Error processing in.mp4: {reason}" in capsys.readouterr().out


def test_a_model_the_license_lacks_exits_1_with_its_message_and_no_traceback(tmp_path, capsys):
    pytest.importorskip("jasna.protection.license_store")
    from jasna.protection import ModelNotLicensedError

    pipeline = MagicMock()
    pipeline.run.side_effect = ModelNotLicensedError("Your key does not include 'ltx-2.5-v4'.")

    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path), pipeline=pipeline)

    assert exit_info.value.code == 1
    assert capsys.readouterr().err.splitlines()[-1:] == ["Your key does not include 'ltx-2.5-v4'."]


def test_a_cli_job_whose_jasna_file_an_antivirus_blocked_names_it_with_what_to_do(tmp_path, capsys):
    from jasna.license_api import InstalledFileBlocked
    from jasna.locales import t

    class BlockedFile(InstalledFileBlocked):
        path = "/opt/jasna/python_extensions/_bisect.so"

    pipeline = MagicMock()
    pipeline.run.side_effect = BlockedFile()
    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path), pipeline=pipeline)

    assert exit_info.value.code == 1
    assert t("ltx_file_blocked", path=BlockedFile.path) in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Folder jobs
# ---------------------------------------------------------------------------

def test_folder_input_rejects_file_shaped_output(tmp_path, capsys):
    out_file = tmp_path / "out.mp4"
    with pytest.raises(SystemExit) as exit_info:
        run_cli(_folder_args(tmp_path, ["a.mp4"], output=out_file))

    assert exit_info.value.code == 2
    assert not out_file.exists()
    assert "--output must be a folder when --input is a folder" in capsys.readouterr().err


def test_folder_prints_each_video_and_its_default_output(tmp_path, capsys):
    run_cli(_folder_args(tmp_path, ["a.mp4", "b.mp4"]))

    printed = capsys.readouterr().out
    assert "[1/2] Processing a.mp4 -> a_out.mp4" in printed
    assert "[2/2] Processing b.mp4 -> b_out.mp4" in printed


def test_single_file_does_not_print_batch_line(tmp_path, capsys):
    run_cli(cli_args(tmp_path))
    assert "Processing" not in capsys.readouterr().out


def test_folder_output_pattern_applies_to_videos(tmp_path, capsys):
    pipeline_cls = run_cli(_folder_args(tmp_path, ["a.mkv", "b.mov"], "--output-pattern", "{original}_restored.mp4"))

    assert [call.kwargs["output_video"].name for call in pipeline_cls.call_args_list] == ["a_restored.mp4", "b_restored.mp4"]
    printed = capsys.readouterr().out
    assert "[1/2] Processing a.mkv -> a_restored.mp4" in printed
    assert "[2/2] Processing b.mov -> b_restored.mp4" in printed


@pytest.mark.parametrize(
    ("names", "pattern", "into_input", "error"),
    [
        (["a.mkv", "b.mov"], "restored.mp4", False, "maps multiple inputs to the same output"),
        (["clip.mp4"], "{original}.mp4", True, "would overwrite an input file"),
    ],
)
def test_folder_output_pattern_rejects_colliding_outputs(tmp_path, capsys, names, pattern, into_input, error):
    output = tmp_path / "in" if into_input else None
    with pytest.raises(SystemExit) as exit_info:
        run_cli(_folder_args(tmp_path, names, "--output-pattern", pattern, output=output))

    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err


def test_folder_video_progress_counts_images_too(tmp_path, capsys):
    argv = _folder_args(tmp_path, ["clip.mp4"])
    write_test_image(tmp_path / "in" / "photo.png")
    with cli_image_models():
        run_cli(argv)

    printed = capsys.readouterr().out
    assert "[1/2] Processing photo.png -> photo_out.png" in printed
    assert "[2/2] Processing clip.mp4 -> clip_out.mp4" in printed


def test_a_folder_is_refused_before_its_images_when_the_gpu_cannot_generate_frames(tmp_path, capsys):
    argv = _folder_args(tmp_path, ["clip.mp4"], "--frame-generation", "2x")
    write_test_image(tmp_path / "in" / "photo.png")
    with (
        cli_image_models(),
        patch("jasna.accelerator.supports_frame_generation", return_value=False),
        pytest.raises(SystemExit) as exit_info,
    ):
        run_cli(argv)

    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert "Frame generation needs an NVIDIA RTX 40-series or newer GPU" in captured.err
    assert "Processing" not in captured.out


def test_post_export_video_command_failure_continues_folder_and_exits_1(tmp_path, capsys):
    command = MagicMock(side_effect=[PostExportVideoCommandError("exit code 7"), None])
    with (
        patch("jasna.post_export_action.run_post_export_video_command", command),
        pytest.raises(SystemExit) as exit_info,
    ):
        run_cli(_folder_args(tmp_path, ["a.mp4", "b.mp4"], "--post-export-video-command", "remux {output}"))

    assert exit_info.value.code == 1
    assert command.call_count == 2
    assert "Error post-processing a.mp4" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (UnsupportedVideoError("yuv422 unsupported"), "Error processing a.mp4: yuv422 unsupported"),
        (NoFramesWrittenError(), "Error processing a.mp4: No video frames could be read"),
    ],
    ids=["unsupported", "no-readable-frames"],
)
def test_a_video_that_cannot_be_processed_fails_the_folder_after_the_rest(tmp_path, capsys, error, message):
    failing, restored = MagicMock(), MagicMock()
    failing.run.side_effect = error

    with (
        cli_environment() as pipeline_cls,
        patch("sys.argv", ["jasna", *_folder_args(tmp_path, ["a.mp4", "b.mp4"])]),
        pytest.raises(SystemExit) as exit_info,
    ):
        pipeline_cls.side_effect = [failing, restored]
        from jasna.main import main
        main()

    assert exit_info.value.code == 1
    restored.run.assert_called_once()
    assert message in capsys.readouterr().out


@requires_gpu
def test_segments_auto_on_a_folder_plans_each_video_and_skips_one_without_mosaics(tmp_path, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    write_scene_source(folder / "a.mp4", [("black", 2), ("white", 2), ("black", 2)])
    write_scene_source(folder / "b.mp4", [("white", 1), ("black", 3)])
    write_scene_source(folder / "c.mp4", [("black", 2)])
    argv = [
        "--input", str(folder), "--output", str(tmp_path / "out"), *_model_args(tmp_path),
        "--segments", "auto", "--detection-score-threshold", "0.5",
    ]
    with patch("jasna.session_factory.build_compiled_detection_model", return_value=BrightnessDetector()):
        pipeline_cls = run_cli(argv)

    planned = {
        call.kwargs["input_video"].name: [(segment.start, segment.end) for segment in call.kwargs["segments"]]
        for call in pipeline_cls.call_args_list
    }
    assert planned == {"a.mp4": [pytest.approx((2.0, 4.0))], "b.mp4": [pytest.approx((0.0, 1.0))]}
    assert "Skipped c.mp4: no mosaics found" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------

@contextmanager
def _stream_server(videos=()):
    """An HLS server mock whose player uploads ``videos`` and then stops; yields it and run_streaming."""
    server = MagicMock(host="127.0.0.1")
    server.wait_for_video.side_effect = [*videos, KeyboardInterrupt]
    with (
        patch("jasna.streaming.HlsStreamingServer", return_value=server) as server_cls,
        patch("jasna.streaming_pipeline.run_streaming") as run_streaming,
    ):
        yield server_cls, server, run_streaming


def test_streaming_an_input_serves_it_and_stops_the_server(tmp_path):
    pipeline = MagicMock()
    with _stream_server() as (_, server, _):
        run_cli(
            ["--stream", "--input", cli_args(tmp_path)[1], *_model_args(tmp_path), "--no-browser",
             "--stream-port", "9999", "--stream-segment-duration", "2.0"],
            pipeline=pipeline,
        )

    server.stop.assert_called_once()


@pytest.mark.parametrize(
    ("with_input", "no_browser", "opened"),
    [(True, False, True), (True, True, False), (False, False, True)],
    ids=["input", "no-browser", "serverless"],
)
def test_streaming_opens_the_player_unless_told_not_to(tmp_path, with_input, no_browser, opened):
    argv = ["--stream", *_model_args(tmp_path), "--stream-port", "8888"]
    argv += ["--input", cli_args(tmp_path)[1]] if with_input else []
    argv += ["--no-browser"] if no_browser else []

    with _stream_server() as (_, server, _), patch("webbrowser.open") as open_browser:
        run_cli(argv)

    assert open_browser.call_args_list == ([((server.page_url,),)] if opened else [])


@pytest.mark.parametrize(
    ("host_args", "warned"), [([], True), (["--stream-host", "127.0.0.1"], False)], ids=["default", "this-pc"]
)
def test_streaming_warns_when_other_devices_can_open_the_player(tmp_path, capsys, host_args, warned):
    argv = ["--stream", "--input", cli_args(tmp_path)[1], *_model_args(tmp_path), "--no-browser",
            "--stream-port", "0", *host_args]

    with patch("jasna.streaming_pipeline.run_streaming"):
        run_cli(argv)

    assert ("--stream-host 127.0.0.1" in capsys.readouterr().out) == warned


def test_serverless_streaming_restores_each_uploaded_video(tmp_path):
    uploaded = tmp_path / "uploaded.mp4"
    uploaded.touch()

    with _stream_server([uploaded]) as (_, server, run_streaming):
        pipeline_cls = run_cli(["--stream", *_model_args(tmp_path), "--no-browser"])

    assert pipeline_cls.call_args.kwargs["input_video"] == uploaded
    run_streaming.assert_called_once_with(pipeline_cls.return_value, server)
    server.unload_video.assert_called_once()
    server.stop.assert_called_once()


def test_serverless_streaming_reports_an_unsupported_upload_and_waits_for_the_next(tmp_path, capsys):
    with _stream_server([tmp_path / "vid.mp4"]) as (_, server, run_streaming):
        run_streaming.side_effect = UnsupportedVideoError("bt2020 not supported")
        run_cli(["--stream", *_model_args(tmp_path), "--no-browser"])

    assert "bt2020 not supported" in capsys.readouterr().out
    server.unload_video.assert_called_once()


@pytest.mark.parametrize(("argv", "amd", "expected"), [([], True, 8), ([], False, 4), (["--batch-size", "2"], True, 2)])
def test_batch_size_defaults_per_vendor_unless_given(monkeypatch, argv, amd, expected):
    import jasna.mosaic.detection_registry as registry

    monkeypatch.setattr(registry, "is_amd_device", lambda _device: amd)
    args = build_parser().parse_args(["--input", "a.mp4", "--output", "b.mp4", *argv])

    assert batch_size_from_args(args) == expected


def test_single_file_output_must_not_be_the_input(tmp_path, capsys):
    args = cli_args(tmp_path)
    (tmp_path / "sub").mkdir()
    args[args.index("--output") + 1] = str(tmp_path / "sub" / ".." / "in.mp4")

    with pytest.raises(SystemExit) as exit_info:
        run_cli(args)

    assert exit_info.value.code == 2
    assert "--output must not be the --input file" in capsys.readouterr().err


def test_ctrl_c_stops_the_cli_with_a_short_message(tmp_path, capsys):
    pipeline = MagicMock()
    pipeline.run.side_effect = KeyboardInterrupt

    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path), pipeline=pipeline)

    assert exit_info.value.code == 130
    assert capsys.readouterr().out.splitlines()[-1] == "Stopped"


@pytest.mark.skipif(sys.platform == "win32", reason="os.kill(SIGTERM) terminates the process on Windows")
def test_sigterm_stops_like_ctrl_c():
    previous = signal.getsignal(signal.SIGTERM)
    try:
        stop_on_termination_signals()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous)


_WAIT_FOR_CTRL_BREAK = """
import time
import jasna.main

def wait_for_ctrl_break():
    print("ready", flush=True)
    while True:
        time.sleep(0.05)

jasna.main._main = wait_for_ctrl_break
jasna.main.main()
"""


@pytest.mark.skipif(sys.platform != "win32", reason="Ctrl+Break is a Windows console event")
def test_ctrl_break_stops_like_ctrl_c():
    child = subprocess.Popen(
        [sys.executable, "-c", _WAIT_FOR_CTRL_BREAK], cwd=Path(__file__).resolve().parents[1],
        stdout=subprocess.PIPE, text=True, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    try:
        assert child.stdout.readline() == "ready\n"
        child.send_signal(signal.CTRL_BREAK_EVENT)
        output, _ = child.communicate(timeout=30)
    finally:
        child.kill()

    assert child.returncode == 130
    assert output.splitlines()[-1] == "Stopped"
