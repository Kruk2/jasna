# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

import json

import pytest
import torch

from jasna import __version__
from jasna.ltx import speed
from jasna.ltx.model_files import LtxModelFiles
from factories import gui_session_config


VAES = ("full", "full")


def test_profile_key_changes_with_the_version_gpu_model_files_and_decode_budget(monkeypatch):
    base = speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment")
    others = {
        speed.profile_key("RTX 4090", "m.safetensors", VAES, "segment"),
        speed.profile_key("RTX 5090", "n.safetensors", VAES, "segment"),
        speed.profile_key("RTX 5090", "m.safetensors", ("half", "full"), "segment"),
        speed.profile_key("RTX 5090", "m.safetensors", ("full", "max"), "segment"),
        speed.profile_key("RTX 5090", "m.safetensors", VAES, "frame"),
    }
    monkeypatch.setattr(speed, "__version__", f"{__version__}-next")
    others.add(speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"))
    assert len(others) == 6 and base not in others


def test_a_trial_shares_the_key_of_the_model_it_stands_in_for(tmp_path):
    trial = LtxModelFiles.placeholder("distilled", fast=True)
    real = LtxModelFiles(tmp_path / "ltx-restore-alpha1-distill8-nvfp4.safetensors.enc", tmp_path, tmp_path)
    assert trial.transformer_name == real.transformer_name == "ltx-restore-alpha1-distill8-nvfp4.safetensors"


def test_rates_round_trip_per_key(tmp_path):
    path = tmp_path / "profile.json"
    assert speed.load_rates(path, "a") == {}
    speed.save_rates(path, "a", {"denoise/window512": 4.0})
    speed.save_rates(path, "b", {"denoise/window512": 9.0})
    assert speed.load_rates(path, "a") == {"denoise/window512": 4.0}
    assert speed.load_rates(path, "b") == {"denoise/window512": 9.0}
    assert speed.load_rates(path, "c") == {}


def test_a_later_run_replaces_what_it_measured_and_keeps_the_rest(tmp_path):
    path = tmp_path / "profile.json"
    speed.save_rates(path, "a", {"denoise/window512": 4.0, "denoise/window768": 9.0})
    speed.save_rates(path, "a", {"denoise/window512": 3.5})
    assert speed.load_rates(path, "a") == {"denoise/window512": 3.5, "denoise/window768": 9.0}


def test_a_failed_write_leaves_the_old_profile_whole(tmp_path, monkeypatch):
    path = tmp_path / "profile.json"
    speed.save_rates(path, "a", {"denoise/window512": 4.0})

    def fail(partial, target):
        raise OSError("disk full")

    monkeypatch.setattr("jasna.os_utils.commit_file", fail)
    with pytest.raises(OSError):
        speed.save_rates(path, "a", {"denoise/window512": 1.0})
    assert json.loads(path.read_text()) == {"a": {"denoise/window512": 4.0}}


WORK = speed.Work(frames=100, megapixels=2.0, windows={512: 3}, crop_megapixels=50.0)


def test_learned_rates_leave_out_cold_windows_and_take_the_rest_per_frame():
    timings = {
        "encode": speed.PassTiming(
            seconds=30.0, warm_seconds=12.0, warm_frames=50, windows=[(512, 121, 6.0), (512, 121, 1.0), (512, 121, 3.0)]
        ),
        "denoise": speed.PassTiming(seconds=40.0, windows=[(512, 121, 4.0), (512, 121, 6.0)]),
    }
    rates = speed.learned_rates(timings, WORK, known={})
    assert rates["encode/window512"] == 2.0
    assert rates["encode/frame"] == pytest.approx((12.0 - 10.0) / (50 * 2.0))
    assert rates["encode/fixed"] == pytest.approx(30.0 - 3 * 2.0 - 100 * 2.0 * rates["encode/frame"])
    assert rates["denoise/window512"] == 5.0
    assert rates["denoise/fixed"] == 25.0


def test_a_short_window_counts_its_share_of_a_full_window_and_each_lengths_first_window_is_cold():
    """A 9-frame window runs 2 of a full window's 16 latent frames; each length compiles its own
    graphs, so its first window is left out."""
    encode = speed.PassTiming(
        seconds=20.0, warm_seconds=8.0, warm_frames=50,
        windows=[(512, 121, 6.0), (512, 9, 3.0), (512, 121, 2.0), (512, 9, 0.25)],
    )
    work = speed.Work(frames=100, megapixels=2.0, windows={512: 2 + 2 / 16}, crop_megapixels=50.0)
    assert speed.learned_rates({"encode": encode}, work, known={})["encode/window512"] == 2.0


def _encode_with_cold_windows(*cold: tuple[int, float]) -> speed.PassTiming:
    """An encode pass that starts with a 121-frame window, meets each ``(frames, seconds)`` of
    ``cold`` as a length's first window, and encodes one full window in 2 s once warm."""
    windows = [(512, 121, 9.0), (512, 121, 2.0)]
    for frames, seconds in cold:
        windows.append((512, frames, seconds))
    return speed.PassTiming(seconds=60.0, warm_seconds=20.0, warm_frames=50, windows=windows)


def _graph_loads(timing: speed.PassTiming, known: dict[str, float]) -> dict[str, float]:
    rates = speed.learned_rates({"encode": timing}, WORK, known)
    return {name: seconds for name, seconds in rates.items() if name.startswith("encode/graph")}


def test_a_window_length_met_for_the_first_time_compiles_and_is_only_noted():
    loads = _graph_loads(_encode_with_cold_windows((65, 40.0)), known={})

    assert loads == {"encode/graph512x121": 0.0, "encode/graph512x65": 0.0}


def test_a_window_length_met_again_times_its_graph_load_beyond_its_warm_encode():
    known = {"encode/graph512x121": 0.0, "encode/graph512x65": 0.0}

    loads = _graph_loads(_encode_with_cold_windows((65, 8.0)), known)

    assert loads == {"encode/graph512x65": pytest.approx(8.0 - 2.0 * 9 / 16)}


def test_a_graph_still_loaded_from_the_last_video_is_not_timed_as_a_load():
    known = {"encode/graph512x121": 0.0, "encode/graph512x65": 3.0}

    loads = _graph_loads(_encode_with_cold_windows((65, 2.0 * 9 / 16 + 0.01)), known)

    assert loads == {}


@pytest.mark.parametrize(
    ("rates", "seconds"),
    [
        pytest.param({"encode/window512": 2.0}, speed.ENCODER_GRAPH_SECONDS, id="none timed yet"),
        pytest.param({"encode/graph512x65": 0.0}, speed.ENCODER_GRAPH_SECONDS, id="lengths only noted"),
        pytest.param({"encode/graph512x65": 9.0, "encode/graph512x121": 7.0, "encode/graph768x9": 0.0}, 7.0, id="the shortest timed load"),
    ],
)
def test_an_encoder_graph_costs_the_shortest_load_this_pc_timed(rates, seconds):
    assert speed.encoder_graph_seconds(rates) == seconds


def test_a_track_of_several_steps_is_timed_without_its_first_step():
    timing = speed.PassTiming()
    timing.add_tracks(512, [121, 121], 3, [(2, 10.0), (2, 12.0), (2, 14.0)])
    timing.add_tracks(768, [121, 121], 3, [(2, 30.0)])
    assert timing.windows == [(512, 121, pytest.approx(4.0 / 4 * 3))] * 2
    assert timing.steps == [(512, 121, 1.0)] * 4


def test_windows_denoised_together_share_a_group_steps_time_by_their_work():
    """A 9-frame window runs 2 of a full window's 16 latent frames, so it gets 2/18 of the step."""
    timing = speed.PassTiming()
    timing.add_tracks(512, [121, 9], 2, [(2, 5.0), (2, 14.0)])
    assert timing.steps == [(512, 121, pytest.approx(8.0)), (512, 9, pytest.approx(1.0))]
    assert timing.windows == [(512, 121, pytest.approx(16.0)), (512, 9, pytest.approx(2.0))]
    assert speed.full_window_seconds([(frames, seconds) for _, frames, seconds in timing.windows]) == pytest.approx(16.0)


def test_a_group_of_some_of_the_windows_is_timed_on_those_windows():
    timing = speed.PassTiming()
    timing.add_tracks(512, [121, 121, 121], 1, [(2, 4.0), (1, 5.0)])
    assert timing.windows == [(512, 121, 2.0), (512, 121, 2.0), (512, 121, 1.0)]


def test_a_one_step_model_learns_its_denoise_rate_from_its_only_step():
    """ltx-basic denoises each window in one step, so a track's first step is all of it (#748)."""
    seconds_per_window = 1.2
    denoise = speed.PassTiming(seconds=25.0)
    denoise.add_tracks(512, [121, 121], 1, [(2, 2 * seconds_per_window)])
    denoise.add_tracks(512, [121, 121, 121], 1, [(2, 2 * seconds_per_window), (1, 3 * seconds_per_window)])
    planned = speed.Work(frames=500, megapixels=2.0, windows={512: 5}, crop_megapixels=50.0)
    rates = speed.learned_rates({"denoise": denoise}, planned, known={})
    video = speed.Work(frames=9000, megapixels=2.0, windows={512: 80}, crop_megapixels=900.0)
    known = {
        "encode/fixed": 0.0, "encode/frame": 0.0, "encode/window512": 0.0,
        "compose/fixed": 0.0, "compose/crop": 0.0, "compose/window512": 0.0,
    }

    fixed, variable = speed.pass_estimates({**known, **rates}, video)["denoise"]

    assert variable == pytest.approx(80 * seconds_per_window)
    assert fixed == pytest.approx(25.0 - 5 * seconds_per_window)
    assert denoise.steps == [(512, 121, pytest.approx(seconds_per_window))] * 5


def test_the_fixed_part_uses_known_rates_for_what_one_window_cannot_time():
    timings = {
        "compose": speed.PassTiming(
            seconds=20.0, warm_seconds=6.0, warm_frames=100, waited_seconds=9.0, windows=[(512, 121, 9.0)]
        )
    }
    work = speed.Work(frames=100, megapixels=1.0, windows={512: 1}, crop_megapixels=30.0)
    rates = speed.learned_rates(timings, work, known={"compose/window512": 1.0})
    assert "compose/window512" not in rates
    assert rates["compose/crop"] == 0.0
    assert rates["compose/fixed"] == 19.0
    assert speed.learned_rates(timings, work, known={}) == {"compose/crop": 0.0}


def test_pass_estimates_need_every_rate_the_plan_uses():
    rates = {
        "encode/fixed": 1.0, "encode/frame": 0.1, "encode/window512": 2.0,
        "denoise/fixed": 10.0, "denoise/window512": 4.0,
        "compose/fixed": 3.0, "compose/crop": 0.2, "compose/window512": 1.0,
    }
    assert speed.pass_estimates(rates, WORK) == {
        "encode": (1.0, pytest.approx(100 * 2.0 * 0.1 + 3 * 2.0)),
        "denoise": (10.0, 12.0),
        "compose": (3.0, pytest.approx(max(50.0 * 0.2, 3 * 1.0))),
    }
    assert speed.pass_estimates(rates, speed.Work(frames=100, megapixels=2.0, windows={768: 1}, crop_megapixels=5.0)) is None


def test_learned_rates_ignore_the_scan():
    timings = {"scan": speed.PassTiming(seconds=5.0, warm_seconds=4.0, warm_frames=90, windows=[(512, 121, 1.0)] * 3)}
    assert speed.learned_rates(timings, WORK, known={}) == {}


def test_run_summary_gives_each_pass_its_wall_time_and_warm_rates_per_canvas():
    timings = {
        "scan": speed.PassTiming(seconds=4.0, units=100, warm_seconds=2.0, warm_frames=90),
        "encode": speed.PassTiming(
            seconds=20.0, units=100, warm_seconds=10.0, warm_frames=90,
            windows=[
                (512, 121, 9.0), (512, 121, 1.0), (512, 121, 3.0), (512, 121, 2.0), (768, 121, 8.0), (768, 121, 4.0)
            ],
        ),
        "denoise": speed.PassTiming(
            seconds=60.0, units=40, windows=[(512, 121, 30.0)],
            steps=[(512, 121, 1.0), (512, 121, 5.0), (512, 121, 2.0), (768, 121, 4.0)],
        ),
        "compose": speed.PassTiming(
            seconds=16.0, units=100, warm_seconds=5.0, warm_frames=90,
            windows=[(512, 121, 7.0), (512, 121, 0.5), (768, 121, 3.0)],
        ),
    }
    work = speed.Work(frames=100, megapixels=2.0, windows={768: 2, 512: 4}, crop_megapixels=50.0)
    assert speed.run_summary("key", timings, work, (1 << 30, 3 << 30), (40, 48)) == [
        "[timing] LTX: 100.0s, 100 frames, full windows 4 at 512, 2 at 768, 40 window-steps, "
        "peak VRAM 1024.0 MiB, LTX worker 3072.0 MiB",
        "[timing] LTX profile: key",
        "[timing] LTX scan: 4.0s, 45.0 frames/s",
        "[timing] LTX encode: 20.0s, 9.0 frames/s, 2.00 s/window at 512, 4.00 s/window at 768",
        "[timing] LTX denoise: 60.0s, 2.67 s/window-step at 512, 4.00 s/window-step at 768, blocks 40/48 resident",
        "[timing] LTX compose: 16.0s, 18.0 frames/s, decode 0.50 s/window at 512",
    ]


def test_run_summary_without_mosaics_has_only_scan_and_compose():
    timings = {
        "scan": speed.PassTiming(seconds=3.0, units=50, warm_seconds=1.0, warm_frames=40),
        "compose": speed.PassTiming(seconds=2.0, units=50),
    }
    assert speed.run_summary("key", timings, speed.Work(frames=50, megapixels=2.0, windows={}, crop_megapixels=0.0), (0, None), None) == [
        "[timing] LTX: 5.0s, 50 frames, full windows 0, 0 window-steps, peak VRAM 0.0 MiB",
        "[timing] LTX profile: key",
        "[timing] LTX scan: 3.0s, 40.0 frames/s",
        "[timing] LTX compose: 2.0s",
    ]


def test_a_job_and_the_gui_get_the_same_profile_key_for_the_same_model_choice(monkeypatch):
    from jasna.gui.models import AppSettings
    from jasna.ltx.model_files import transformer_name

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "RTX 5090")
    settings = AppSettings(ltx_model="distilled4", ltx_fast=False, ltx_vae_encoder="half", ltx_vae_decoder="auto")
    config = gui_session_config(settings)

    key = speed.model_profile_key("cuda:0", settings, speed.SEGMENT_BUDGET)

    assert key == speed.model_profile_key(torch.device("cuda:0"), config, speed.SEGMENT_BUDGET)
    assert key == speed.profile_key(
        "RTX 5090", transformer_name("distilled4", fast=False, previous=False), ("half", "full"), "segment"
    )
    assert key != speed.model_profile_key("cuda:0", settings, speed.FREE_VRAM_BUDGET)


def test_segment_estimate_uses_the_learned_rates_of_this_gpu_and_model(tmp_path):
    path = tmp_path / "profile.json"
    rates = {f"{stage}/fixed": 10.0 for stage in speed.TIMED_PASSES}
    rates.update({"encode/window512": 1.0, "denoise/window512": 4.0, "compose/window512": 2.0})
    rates.update({"encode/frame": 0.01, "compose/crop": 0.1})
    speed.save_rates(path, speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"), rates)

    seconds = speed.segment_estimate_seconds(
        path, speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"), frames=300, fps=30.0, megapixels=2.0, window_hop=88
    )

    a_36_frame_window_runs_41_frames = 6 / 16
    windows = 3 + a_36_frame_window_runs_41_frames
    window_frames = 3 * 121 + (300 - 3 * 88)
    crop_megapixels = window_frames * 512 * 512 / 1e6
    assert seconds == pytest.approx(
        30.0 + windows * (1.0 + 4.0) + 300 * 2.0 * 0.01 + max(windows * 2.0, crop_megapixels * 0.1)
    )


def test_a_segment_that_fits_one_window_is_estimated_at_its_short_windows_share(tmp_path):
    path = tmp_path / "profile.json"
    rates = {f"{stage}/fixed": 10.0 for stage in speed.TIMED_PASSES}
    rates.update({"encode/window512": 16.0, "denoise/window512": 32.0, "compose/window512": 16.0})
    rates.update({"encode/frame": 0.0, "compose/crop": 0.0})
    speed.save_rates(path, speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"), rates)

    seconds = speed.segment_estimate_seconds(
        path, speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"), frames=30, fps=30.0, megapixels=2.0, window_hop=88
    )

    latents_of_a_33_frame_window = 5
    assert seconds == pytest.approx(30.0 + latents_of_a_33_frame_window * (1.0 + 2.0 + 1.0))


def test_segment_estimate_without_a_profile_assumes_five_times_the_range(tmp_path):
    seconds = speed.segment_estimate_seconds(
        tmp_path / "missing.json", speed.profile_key("RTX 5090", "m.safetensors", VAES, "segment"), frames=600, fps=30.0, megapixels=2.0, window_hop=88
    )
    assert seconds == pytest.approx(30.0 + 5 * 20.0)


def _speed_test_timings() -> dict[str, speed.PassTiming]:
    """An RTX 3080 speed test (0.11.2 log): 209 frames at 1080p, 6 windows at 512, 15 steps;
    compose's 108.9 s split into a 20 s decoder load, 6 decodes of 4.25 s it waited for and blending."""
    return {
        "encode": speed.PassTiming(
            seconds=103.1, units=209, warm_seconds=6 * 1.86 + 2.0, warm_frames=201, windows=[(512, 121, 1.86)] * 6
        ),
        "denoise": speed.PassTiming(seconds=266.7, units=90, windows=[(512, 121, 2.31 * 15)] * 3),
        "compose": speed.PassTiming(
            seconds=108.9, units=209, warm_seconds=108.9 - 20.0, warm_frames=201, waited_seconds=6 * 4.25,
            windows=[(512, 121, 4.25)] * 6,
        ),
    }


def test_a_long_video_with_few_mosaics_is_estimated_from_the_speed_test_within_a_fifth():
    """Blending costs the same per megapixel of window crop on the speed test's frames (two
    mosaics on every frame) as on a video's, but far more per frame; a frame without a
    mosaic is only copied."""
    speed_test = speed.Work(frames=209, megapixels=1920 * 1080 / 1e6, windows={512: 6}, crop_megapixels=400.0)
    timings = _speed_test_timings()
    rates = speed.learned_rates(timings, speed_test, known={})
    video = speed.Work(frames=9000, megapixels=1920 * 1080 / 1e6, windows={512: 29}, crop_megapixels=900.0)

    estimate = sum(fixed + per_unit for fixed, per_unit in speed.pass_estimates(rates, video).values())

    blending_per_crop_megapixel = (108.9 - 20.0 - 6 * 4.25) / (400.0 * 201 / 209)
    copy_seconds_per_frame = 0.002
    actual = (
        103.1 - 6 * 1.86 - 2.0 + 29 * 1.86 + 2.0 * 9000 / 201
        + 266.7 - 6 * 2.31 * 15 + 29 * 2.31 * 15
        + 20.0 + 29 * 4.25 + 900.0 * blending_per_crop_megapixel + 9000 * copy_seconds_per_frame
    )
    assert estimate == pytest.approx(actual, rel=0.2)


def test_a_video_of_unknown_length_counts_no_crop_per_frame():
    work = speed.Work(frames=0, megapixels=2.0, windows={512: 1}, crop_megapixels=30.0)
    assert work.frame_units("compose", 10) == {"compose/crop": 0.0}


def test_compose_learned_while_decode_bound_estimates_a_blend_bound_run():
    """Compose decodes the next window while it blends frames, so it takes the longer of
    the two: here 10 decodes of 2 s hide 4 s of blending (the frame loop waits 16 s)."""
    decode_bound = speed.Work(frames=100, megapixels=2.0, windows={512: 10}, crop_megapixels=40.0)
    timings = {
        "compose": speed.PassTiming(
            seconds=25.0, units=100, warm_seconds=20.0, warm_frames=100, waited_seconds=16.0,
            windows=[(512, 121, 2.0)] * 10,
        )
    }
    rates = speed.learned_rates(timings, decode_bound, known={})
    blend_bound = speed.Work(frames=100, megapixels=2.0, windows={512: 2}, crop_megapixels=400.0)

    fixed, variable = speed.pass_estimates(
        {**rates, "encode/fixed": 0.0, "encode/frame": 0.0, "encode/window512": 0.0,
         "denoise/fixed": 0.0, "denoise/window512": 0.0},
        blend_bound,
    )["compose"]

    actual = 5.0 + max(2 * 2.0, 400.0 * 4.0 / 40.0)
    assert fixed + variable == pytest.approx(actual)
