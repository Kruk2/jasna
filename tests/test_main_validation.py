# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import argparse
import json
import re
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import pytest

from factories import (
    cli_args,
    cli_environment,
    cli_image_models,
    cli_video_job,
    run_cli,
    video_metadata,
    write_test_image,
)
from jasna import main
from jasna.media.splice import KeyframeIndex
from jasna.segments import SegmentRange

pytestmark = pytest.mark.usefixtures("nvidia_vendor")

H264_SOURCE = video_metadata(codec_name="h264", num_frames=240, pixel_format="yuv420p", profile="High")


H264_KEYFRAMES = KeyframeIndex((0, 48, 96, 144, 192), Fraction(1, 24), 0, 240)


@contextmanager
def _h264_source():
    """A 10-second H.264 input with a keyframe every 2 seconds."""
    with (
        patch("jasna.media.probe.get_video_meta_data", return_value=H264_SOURCE),
        patch("jasna.media.probe.restoration_metadata", return_value=H264_SOURCE),
        patch("jasna.media.splice.probe_keyframes", return_value=H264_KEYFRAMES),
    ):
        yield


def _segment_job(tmp_path, *extra):
    """The job the CLI plans for the second second of the H.264 input."""
    with _h264_source():
        return cli_video_job(cli_args(tmp_path, "--segments", "1-2", *extra))[1]


def test_segments_keep_the_source_codec_and_reach_the_pipeline(tmp_path):
    with _h264_source():
        kwargs = run_cli(cli_args(tmp_path, "--segments", "1-2")).call_args.kwargs

    assert kwargs["segments"] == kwargs["splice_plan"].segments == (SegmentRange(1, 2),)
    assert (kwargs["config"].codec, kwargs["config"].encoder_settings) == ("h264", {"cq": 25})


def test_segments_use_cq_only_when_the_codec_is_the_source_codec(tmp_path):
    assert _segment_job(tmp_path, "--codec", "h264", "--cq", "31").config.encoder_settings == {"cq": 31}
    assert _segment_job(tmp_path, "--cq", "31").config.encoder_settings == {"cq": 25}


def test_ltx_accepts_segments(tmp_path):
    job = _segment_job(tmp_path, "--restoration-model-name", "ltx", "--ltx-seed", "3")

    assert (job.config.restoration_model_name, job.config.ltx_seed) == ("ltx", 3)
    assert job.splice_plan.segments == (SegmentRange(1, 2),)


def test_ltx_runs_with_a_warning_for_each_basicvsrpp_clip_option(tmp_path, capsys):
    job = _segment_job(tmp_path, "--restoration-model-name", "ltx", "--temporal-overlap", "12", "--rtx-scale", "2")

    assert job.config.restoration_model_name == "ltx"
    warnings = capsys.readouterr().err
    assert "Warning: --temporal-overlap has no effect with an LTX model" in warnings
    assert "Warning: --rtx-scale has no effect with an LTX model" in warnings


def test_a_cli_job_warns_once_that_it_encodes_on_the_cpu(tmp_path, caplog):
    with caplog.at_level("WARNING", logger="jasna.media.video_encoder"):
        config, _ = cli_video_job(cli_args(tmp_path), gpu_encoder_failure="hevc_nvenc: no device")

    assert config.encoder_vendor == "cpu"
    warnings = [record.getMessage() for record in caplog.records if record.name == "jasna.media.video_encoder"]
    assert len(warnings) == 1
    assert "Jasna encodes on the CPU instead" in warnings[0]


def test_a_cli_job_on_the_cpu_encoder_says_so_at_the_default_log_level(tmp_path, caplog):
    run_cli(cli_args(tmp_path), gpu_encoder_failure="hevc_nvenc: no device")

    notes = [record for record in caplog.records if record.name == "jasna.media.video_encoder"]
    assert [record.levelname for record in notes] == ["WARNING"]
    assert "Jasna encodes on the CPU instead" in notes[0].getMessage()


def test_ltx_trial_needs_no_model_files_or_download(tmp_path, capsys):
    with (
        patch("jasna.accelerator.is_nvidia_device", return_value=True),
        patch("jasna.ltx.model_files.LtxModelFiles.from_dir", side_effect=AssertionError("reads model files")),
        patch("jasna.ltx.model_files.missing_downloads", side_effect=AssertionError("offers a download")),
        patch("jasna.ltx.transformer.require_kernels"),
    ):
        pipeline_cls = run_cli(cli_args(
            tmp_path, "--restoration-model-name", "ltx-undistilled", "--ltx-trial", missing=("--restoration-model-path",),
        ))

    config = pipeline_cls.call_args.kwargs["config"]
    assert (config.restoration_model_name, config.ltx_model, config.ltx_trial) == ("ltx", "undistilled", True)
    assert "LTX trial mode: output is not restored" in capsys.readouterr().out


def test_ltx_offers_the_download_when_its_model_folder_is_missing(tmp_path):
    with (
        patch("jasna.ltx.model_files.missing_downloads", side_effect=RuntimeError("offers a download")),
        pytest.raises(RuntimeError, match="offers a download"),
    ):
        run_cli(cli_args(tmp_path, "--restoration-model-name", "ltx", missing=("--restoration-model-path",)))


def test_none_takes_no_restoration_model(tmp_path):
    source, detector = tmp_path / "in.mp4", tmp_path / "det.onnx"
    source.touch()
    detector.touch()
    with patch("jasna.mosaic.detection_registry.require_detection_model_weights", return_value=detector):
        config, _ = cli_video_job([
            "--input", str(source), "--output", str(tmp_path / "out.mkv"),
            "--restoration-model-name", "none", "--sharpen", "0.3",
        ])

    assert (config.restoration_model_name, config.restoration_model_path) == ("none", None)


LTX_NEEDED = (
    "needs --restoration-model-name ltx-basic, ltx, ltx-v1, ltx-4step, ltx-4step-v1, ltx-8step or ltx-undistilled"
)
RESTORATION_MODEL_NEEDED = "needs --restoration-model-name basicvsrpp or an LTX model"


@pytest.mark.parametrize(
    ("args", "missing", "error"),
    [
        (["--segments", "1-2", "--codec", "av1"], (), "with --segments output codec must match input; pass --codec h264"),
        (["--segments", "1-2", "--codec", "hevc"], (), "with --segments output codec must match input; pass --codec h264"),
        (["--segments", "1-2", "--codec=hevc"], (), "with --segments output codec must match input; pass --codec h264"),
        (["--ltx-auto-split", "5"], (), f"--ltx-auto-split {LTX_NEEDED}"),
        (["--restoration-model-name", "ltx", "--ltx-auto-split", "-1"], (),
         "--ltx-auto-split must be a percentage from 0 to 100; 0 turns it off"),
        (["--ltx-trial"], (), f"--ltx-trial {LTX_NEEDED}"),
        (["--ltx-fast"], (), LTX_NEEDED),
        (["--ltx-large-canvas"], (), LTX_NEEDED),
        (["--ltx-overlap", "33"], (), LTX_NEEDED),
        (["--ltx-vae-encoder", "max"], (), LTX_NEEDED),
        (["--ltx-vae-decoder", "half"], (), LTX_NEEDED),
        (["--restoration-model-name", "ltx", "--ltx-vae-decoder", "quarter"], (), "argument --ltx-vae-decoder: invalid choice"),
        (["--ltx-seed", "7"], (), LTX_NEEDED),
        (["--restoration-model-name", "ltx-undistilled", "--ltx-auto-split", "0", "--no-compile-basicvsrpp"], (),
         "--compile-basicvsrpp needs --restoration-model-name basicvsrpp or --ltx-auto-split"),
        (["--restoration-model-name", "none", "--temporal-overlap", "12"], (),
         "--temporal-overlap needs --restoration-model-name basicvsrpp"),
        (["--tvai-denoise"], (), "--tvai-denoise needs --secondary-restoration tvai"),
        (["--stream", "--restoration-model-name", "ltx"], (), "--restoration-model-name ltx does not support --stream"),
        (["--stream", "--restoration-model-name", "none"], (), "--restoration-model-name none does not support --stream"),
        (["--restoration-model-name", "none", "--segments", "1-2"], (), "--segments needs a restoration model"),
        (["--restoration-model-name", "none", "--ltx-seed", "7"], (), LTX_NEEDED),
        (["--restoration-model-name", "none"], (), f"--restoration-model-path {RESTORATION_MODEL_NEEDED}"),
        (["--stream", "--retarget-high-fps", "on"], (), "--retarget-high-fps on is only supported for offline exports"),
        (["--stream", "--fmp4"], (), "--fmp4 is only supported for offline exports"),
        (["--stream", "--codec", "h264"], (), "--codec is only supported for offline exports"),
        (["--stream", "--video-encoder", "cpu"], (), "--video-encoder is only supported for offline exports"),
        (["--stream", "--cq", "20"], (), "--cq is only supported for offline exports"),
        (["--stream", "--encoder-settings", "preset=p5"], (), "--encoder-settings is only supported for offline exports"),
        (["--segments", "10-20", "--fmp4"], (), "--fmp4 cannot be combined with --segments"),
        (["--stream", "--frame-generation", "2x"], (), "--frame-generation is only supported for offline exports"),
        (["--segments", "10-20", "--frame-generation", "2x"], (), "--frame-generation cannot be combined with --segments"),
        (["--frame-generation", "4x"], (), "argument --frame-generation: invalid choice"),
        (["--stream", "--upscale", "span"], (), "--upscale is only supported for offline exports"),
        (["--segments", "10-20", "--upscale", "rtx-super-res"], (), "--upscale cannot be combined with --segments"),
        (["--segments", "auto", "--upscale", "span"], (), "--upscale cannot be combined with --segments"),
        (["--segments", "auto", "--frame-generation", "2x"], (), "--frame-generation cannot be combined with --segments"),
        (["--segments", "auto", "--restoration-model-name", "none"], (), "--segments needs a restoration model"),
        (["--upscale", "span", "--upscale-height", "1081"], (), "Upscale height must be an even number from 480 to 4320"),
        (["--upscale", "span", "--upscale-height", "478"], (), "Upscale height must be an even number"),
        (["--upscale", "span", "--upscale-height", "4322"], (), "Upscale height must be an even number"),
        (["--upscale", "span", "--upscale-strength", "1.5"], (), "Upscale strength must be in"),
        (["--codec", "vp9"], (), "argument --codec: invalid choice: 'vp9'"),
        (["--codec", "av1", "--encoder-settings", "profile=main"], (), "for codec av1.*profile"),
        (["--batch-size", "0"], (), "Batch size must be > 0"),
        (["--max-clip-size", "0"], (), "Max clip size must be > 0"),
        (["--temporal-overlap", "-1"], (), "Temporal overlap must be >= 0"),
        (["--max-clip-size", "10", "--temporal-overlap", "10"], (), "Temporal overlap must satisfy"),
        (["--max-clip-size", "10", "--temporal-overlap", "5"], (), "Temporal overlap must satisfy"),
        (["--detection-score-threshold", "1.5"], (), "Detection score threshold must be in"),
        (["--sharpen", "1.5"], (), "Sharpening must be in"),
        (["--sharpen", "-0.1"], (), "Sharpening must be in"),
        (["--post-export-action", "command"], (), "--post-export-command is required"),
        ([], ("--input",), "input not found"),
        ([], ("--restoration-model-path",), "restoration model not found"),
        ([], ("--detection-model-path",), "Detection model weights not found"),
    ],
)
def test_invalid_arguments_are_a_usage_error(tmp_path, capsys, args, missing, error):
    with _h264_source(), pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path, *args, missing=missing))

    assert exit_info.value.code == 2
    assert re.search(error, capsys.readouterr().err)


def test_an_option_the_gpu_cannot_run_is_a_usage_error(tmp_path, capsys):
    from jasna.accelerator import AcceleratorVendor

    with (
        patch("jasna.accelerator.vendor_for_device", return_value=AcceleratorVendor.AMD),
        patch("jasna.main.check_amd_amf_runtime", return_value=(True, "AMF 1.5.0")),
        pytest.raises(SystemExit) as exit_info,
    ):
        run_cli(cli_args(tmp_path, "--secondary-restoration", "rtx-super-res"))

    assert exit_info.value.code == 2
    assert "Secondary restoration 'rtx-super-res' is not available in the AMD build yet" in capsys.readouterr().err


def test_video_to_stdout_skips_the_gpu_encoder(tmp_path):
    kwargs = run_cli(cli_args(tmp_path, "--output", "-")).call_args.kwargs

    assert (kwargs["output_video"], kwargs["config"].encoder_vendor) == (Path("-"), "cpu")


@pytest.mark.parametrize(
    ("option", "args"),
    [
        ("--segments", ["--segments", "1-2"]),
        ("--stream", ["--stream"]),
        ("--fmp4", ["--fmp4"]),
        ("--codec", ["--codec", "h264"]),
        ("--video-encoder", ["--video-encoder", "cpu"]),
        ("--cq", ["--cq", "20"]),
        ("--encoder-settings", ["--encoder-settings", "bf=2"]),
        ("--split-encode", ["--split-encode"]),
        ("--post-export-video-command", ["--post-export-video-command", "echo {output}"]),
    ],
)
def test_video_to_stdout_refuses_options_that_need_a_file(tmp_path, capsys, option, args):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path, "--output", "-", *args))

    assert exit_info.value.code == 2
    assert f"{option} needs a video file" in capsys.readouterr().err


def test_video_to_stdout_needs_a_pipe_not_a_terminal(tmp_path, capsys):
    with patch("sys.stdout.isatty", return_value=True), pytest.raises(SystemExit):
        run_cli(cli_args(tmp_path, "--output", "-"))

    assert "pipe it" in capsys.readouterr().err


def test_video_to_stdout_needs_one_video_file(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_cli(cli_args(tmp_path, "--input", str(tmp_path), "--output", "-"))

    assert "--input must be a video file" in capsys.readouterr().err


def test_usage_error_is_one_short_message(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run_cli(cli_args(tmp_path, "--stream", "--fmp4"))
    assert capsys.readouterr().err.splitlines() == [
        "jasna: error: --fmp4 is only supported for offline exports",
        "Run 'jasna --help' to see all options.",
    ]


@pytest.mark.parametrize("model", ["ltx", "ltx-undistilled"])
def test_ltx_on_an_old_linux_kernel_is_a_usage_error(tmp_path, capsys, model):
    with (
        _h264_source(),
        patch.object(main, "old_linux_kernel_for_ltx", return_value="5.4.0-216-generic"),
        pytest.raises(SystemExit) as exit_info,
    ):
        run_cli(cli_args(tmp_path, "--restoration-model-name", model))

    assert exit_info.value.code == 2
    assert "Linux kernel 5.8 or newer" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "missing", "error"),
    [
        (["--restoration-model-name", "ltx-undistilled", "--ltx-auto-split", "0", "--denoise", "low"], (),
         "--restoration-model-name ltx-undistilled supports --denoise only with --ltx-auto-split"),
        (["--restoration-model-name", "ltx", "--ltx-auto-split", "10", "--secondary-restoration", "unet-4x"], (),
         "--restoration-model-name ltx does not support --secondary-restoration unet-4x"),
        ([], ("--input",), "input not found"),
    ],
)
def test_argument_mistakes_are_reported_before_the_gpu_check(tmp_path, capsys, args, missing, error):
    with (
        patch("jasna.main._check_system", side_effect=AssertionError("checked the GPU first")),
        pytest.raises(SystemExit),
    ):
        run_cli(cli_args(tmp_path, *args, missing=missing))
    assert error in capsys.readouterr().err


@pytest.mark.parametrize(
    ("gpu", "message"),
    [("no_cuda", "No compatible GPU was found"), (("GPU", 5, 0), "Compute capability 7.5+ required (GPU: 5.0)")],
)
def test_an_unsupported_gpu_stops_the_cli(tmp_path, capsys, gpu, message):
    with (
        cli_environment(),
        patch("jasna.main.check_supported_gpu", return_value=(False, gpu)),
        patch("sys.argv", ["jasna", *cli_args(tmp_path)]),
        pytest.raises(SystemExit) as exit_info,
    ):
        main.main()

    assert exit_info.value.code == 1
    assert message in capsys.readouterr().out


@contextmanager
def _system_checks_pass(*, driver: str):
    with (
        patch.object(main, "check_ascii_install_path", return_value=(True, "/jasna")),
        patch.object(main, "check_required_executables"),
        patch.object(main, "check_supported_gpu", return_value=(True, "ok")),
        patch.object(main, "check_gpu_driver_version", return_value=(True, driver)),
        patch.object(main, "install_on_hard_disk", return_value=False),
        patch.object(main, "leftover_install_dll", return_value=None),
        patch.object(main, "_unused_nvidia_card", return_value=None),
    ):
        yield


@pytest.mark.parametrize("driver_ok", [False, None])
def test_cli_reports_amd_driver_failures_and_warnings(capsys, driver_ok):
    with (
        _system_checks_pass(driver="ROCm 10.1"),
        patch.object(main, "check_gpu_driver_version", return_value=(driver_ok, "ROCm 10.1; AMD driver needs attention")),
        patch("jasna.accelerator.is_amd_device", return_value=True),
        patch.object(main, "check_amd_amf_runtime", return_value=(True, "AMF")),
    ):
        if driver_ok is False:
            with pytest.raises(SystemExit) as exit_info:
                main._check_system(argparse.Namespace(device="cuda:0"))
            assert exit_info.value.code == 1
        else:
            main._check_system(argparse.Namespace(device="cuda:0"))
    out = capsys.readouterr().out
    assert ("Error:" if driver_ok is False else "Warning:") in out
    assert "AMD driver needs attention" in out
    assert "NVIDIA driver" not in out


@pytest.mark.parametrize("hard_disk", [True, False])
def test_cli_warns_when_installed_on_a_hard_disk(capsys, hard_disk):
    with (
        _system_checks_pass(driver="620"),
        patch("jasna.accelerator.is_nvidia_device", return_value=False),
        patch.object(main, "install_on_hard_disk", return_value=hard_disk),
    ):
        main._check_system(argparse.Namespace(device="cuda:0"))
    assert ("installed on a hard disk drive (HDD)" in capsys.readouterr().out) is hard_disk


@pytest.mark.parametrize("card", ["NVIDIA GeForce RTX 4070 Ti", None])
def test_cli_warns_when_the_amd_version_cannot_use_the_nvidia_card_of_the_pc(capsys, card):
    with (
        _system_checks_pass(driver="620"),
        patch("jasna.accelerator.is_nvidia_device", return_value=False),
        patch.object(main, "_unused_nvidia_card", return_value=card),
    ):
        main._check_system(argparse.Namespace(device="cuda:0"))
    out = capsys.readouterr().out
    assert ("NVIDIA GeForce RTX 4070 Ti" in out and "Download the NVIDIA version" in out) is (card is not None)


@pytest.mark.parametrize("leftover", ["c10.dll", None])
def test_cli_stops_when_an_older_version_left_dlls_in_the_folder(capsys, leftover):
    with (
        _system_checks_pass(driver="620"),
        patch("jasna.accelerator.is_nvidia_device", return_value=False),
        patch.object(main, "leftover_install_dll", return_value=leftover),
    ):
        if leftover:
            with pytest.raises(SystemExit) as exit_info:
                main._check_system(argparse.Namespace(device="cuda:0"))
            assert exit_info.value.code == 1
        else:
            main._check_system(argparse.Namespace(device="cuda:0"))
    out = capsys.readouterr().out
    assert ("older version" in out and "c10.dll" in out) is (leftover is not None)


@pytest.mark.parametrize(
    "platform,hint",
    [("linux", "https://repo.radeon.com/amf/"), ("win32", "https://www.amd.com/en/support/download/drivers.html")],
)
def test_cli_stops_on_amd_without_the_amf_runtime(capsys, platform, hint):
    with (
        _system_checks_pass(driver="ROCm 10.0"),
        patch("jasna.accelerator.is_amd_device", return_value=True),
        patch.object(main, "check_amd_amf_runtime", return_value=(False, "cannot open libamfrt64.so.1")),
        patch.object(main.sys, "platform", platform),
        pytest.raises(SystemExit) as exit_info,
    ):
        main._check_system(argparse.Namespace(device="cuda:0"))
    out = capsys.readouterr().out
    assert exit_info.value.code == 1
    assert "AMF video runtime is missing" in out
    assert hint in out


def test_cli_continues_on_amd_with_the_amf_runtime(capsys):
    with (
        _system_checks_pass(driver="ROCm 10.0"),
        patch("jasna.accelerator.is_amd_device", return_value=True),
        patch.object(main, "check_amd_amf_runtime", return_value=(True, "libamfrt64.so.1")),
    ):
        main._check_system(argparse.Namespace(device="cuda:0"))
    assert "AMF" not in capsys.readouterr().out


def test_dlss5_outside_windows_is_a_usage_error(tmp_path, capsys):
    with patch.object(main.sys, "platform", "linux"), pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path, "--upscale", "dlss5"))

    assert exit_info.value.code == 2
    assert "jasna: error: DLSS 5 upscaling runs on Windows only" in capsys.readouterr().err


def test_frame_generation_on_an_older_gpu_is_a_usage_error(tmp_path, capsys):
    with (
        patch("jasna.accelerator.supports_frame_generation", return_value=False),
        pytest.raises(SystemExit) as exit_info,
    ):
        run_cli(cli_args(tmp_path, "--frame-generation", "2x"))

    assert exit_info.value.code == 2
    assert "Frame generation needs an NVIDIA RTX 40-series or newer GPU" in capsys.readouterr().err


def _scan_args(tmp_path, *extra):
    source, detector = tmp_path / "in.mp4", tmp_path / "det.onnx"
    source.touch()
    detector.touch()
    return ["--input", str(source), "--detection-model-path", str(detector), *extra]


@pytest.mark.parametrize("vr_mode,expected_size", [("off", 0.25), ("tb", 0.5)])
def test_scan_output_writes_the_scan_and_restores_nothing(tmp_path, vr_mode, expected_size):
    import torch

    masks = torch.zeros((3, 90, 160), dtype=torch.uint8)
    masks[1, 9:27, :32] = 1
    masks[1, 54:63, 120:] = 1
    batches = [([0.0], [0.1], masks[:1]), ([1.0, 2.0], [0.9, 0.2], masks[1:])]
    with (
        _h264_source(),
        patch("jasna.mosaic.detection_registry.build_detection_model"),
        patch("jasna.media.video_decoder.VideoReader"),
        patch("jasna.mosaic_scan.scan_batches", return_value=batches),
    ):
        pipeline_cls = run_cli(_scan_args(tmp_path, "--scan-output", str(tmp_path / "scan.json"),
                                          "--detection-score-threshold", "0.5", "--vr-mode", vr_mode))

    report = json.loads((tmp_path / "scan.json").read_text(encoding="utf-8"))
    assert pipeline_cls.call_count == 0
    assert (report["width"], report["detection_score_threshold"]) == (H264_SOURCE.video_width, 0.5)
    assert report["samples"][0] == {"t": 0.0, "score": 0.1, "size": 0.0}
    assert report["samples"][1] == {
        "t": 1.0, "score": 0.9, "size": expected_size,
        "boxes": [[0.75, 0.6, 0.25, 0.1], [0.0, 0.1, 0.2, 0.2]],
    }
    assert "boxes" not in report["samples"][2]
    assert report["ranges"] == [{"start": 0.5, "end": 2.5, "max_size": expected_size}]


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (["--output", "out.mkv"], "--scan-output only scans and writes no video; leave out --output"),
        (["--restoration-model-name", "ltx"], "--restoration-model-name does not work with --scan-output"),
        (["--segments", "1-2"], "--segments does not work with --scan-output"),
        (["--stream"], "--stream does not work with --scan-output"),
        (["--codec", "h264"], "--codec does not work with --scan-output"),
        (["--upscale", "span"], "--upscale does not work with --scan-output"),
    ],
)
def test_scan_output_refuses_restoration_options(tmp_path, capsys, args, error):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(_scan_args(tmp_path, "--scan-output", str(tmp_path / "scan.json"), *args))

    assert exit_info.value.code == 2
    assert error in capsys.readouterr().err


@pytest.mark.parametrize("seconds", ["-0.1", "nan", "inf"])
def test_scan_interval_rejects_invalid_seconds(tmp_path, capsys, seconds):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(_scan_args(tmp_path, "--scan-output", str(tmp_path / "scan.json"), "--scan-interval", seconds))

    assert exit_info.value.code == 2
    assert "--scan-interval must be a finite number of seconds" in capsys.readouterr().err


def test_scan_interval_needs_scan_output_even_for_one_second(tmp_path, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_cli(cli_args(tmp_path, "--scan-interval", "1"))

    assert exit_info.value.code == 2
    assert "--scan-interval needs --scan-output" in capsys.readouterr().err


def test_scan_output_needs_a_video_not_an_image(tmp_path, capsys):
    image = tmp_path / "in.png"
    image.touch()
    with pytest.raises(SystemExit):
        run_cli(["--input", str(image), "--scan-output", str(tmp_path / "scan.json")])

    assert "--input must be a video or a folder" in capsys.readouterr().err


def test_an_image_refuses_a_detection_score_threshold_out_of_range(tmp_path, capsys):
    image = write_test_image(tmp_path / "in.png")

    with cli_image_models(), pytest.raises(SystemExit) as exit_info:
        run_cli(["--input", str(image), "--output", str(tmp_path / "out.png"), "--detection-score-threshold", "5"])

    assert exit_info.value.code == 2
    assert "Detection score threshold must be in [0, 1]" in capsys.readouterr().err
