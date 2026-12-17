# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""The CLI and the GUI give one verdict on options that cannot be combined."""

import itertools
from pathlib import Path
from unittest.mock import patch

import pytest

from factories import gui_session_config
from jasna import main
from jasna.cli_parser import build_parser
from jasna.gui.models import AppSettings, JobItem
from jasna.gui.validation import option_errors
from jasna.gui.video_session import SETTINGS_LEFT_OUT
from jasna.segments import SegmentRange
from jasna.session_config import option_problems

pytestmark = pytest.mark.usefixtures("nvidia_vendor")

_MODELS = {  # restoration model, LTX only for big mosaics -> its command line
    ("basicvsrpp", False): [],
    ("ltx", False): ["--restoration-model-name", "ltx", "--ltx-auto-split", "0"],
    ("ltx", True): ["--restoration-model-name", "ltx", "--ltx-auto-split", "10"],
    ("none", False): ["--restoration-model-name", "none"],
}
_COMBINATIONS = list(itertools.product(
    _MODELS, ("none", "unet-4x", "tvai", "rtx-super-res"), ("none", "low"), (False, True),
    ("none", "span"), ("none", "2x"), (False, True), (False, True),
))


def _cli_refuses(tmp_path: Path, argv: list[str]) -> bool:
    source = tmp_path / "in.mp4"
    source.touch()
    parser = build_parser()
    args = parser.parse_args(["--input", str(source), "--output", str(tmp_path / "out.mp4"), *argv])
    try:
        with patch.object(main, "old_linux_kernel_for_ltx", return_value=None):
            main._validate_args(parser, args)
    except SystemExit:
        return True
    return False


@pytest.mark.parametrize(
    ("model", "secondary", "denoise", "tvai_denoise", "upscale", "frame_generation", "fmp4", "has_ranges"),
    _COMBINATIONS,
)
def test_the_cli_and_the_gui_refuse_the_same_option_combinations(
    tmp_path, model, secondary, denoise, tvai_denoise, upscale, frame_generation, fmp4, has_ranges
) -> None:
    """Wiring only: the CLI and the GUI both ask ``option_problems`` and follow its answer. Which
    combinations it refuses is pinned by the tables in ``test_session_config.py``,
    ``test_main_validation.py`` and ``test_gui_tvai_validation.py``."""
    restoration_model, routing = model
    problems = option_problems(
        restoration_model=restoration_model, routing=routing, secondary_restoration=secondary,
        denoise_strength=denoise, tvai_denoise=tvai_denoise, upscale_model=upscale,
        frame_generation=frame_generation, fmp4=fmp4, retarget_high_fps="auto", has_ranges=has_ranges,
        streaming=False,
    )
    argv = [
        *_MODELS[model], "--secondary-restoration", secondary, "--denoise", denoise, "--upscale", upscale,
        "--frame-generation", frame_generation,
        *(["--tvai-denoise"] if tvai_denoise else []), *(["--fmp4"] if fmp4 else []),
        *(["--segments", "1-2"] if has_ranges else []),
    ]
    settings = AppSettings(
        restoration_model=restoration_model, ltx_auto_split=routing, secondary_restoration=secondary,
        denoise_strength=denoise, tvai_denoise=tvai_denoise, upscale_model=upscale,
        frame_generation=frame_generation, fmp4=fmp4,
    )
    job = JobItem(path=Path("in.mp4"), segments=(SegmentRange(1.0, 2.0),) if has_ranges else ())

    assert _cli_refuses(tmp_path, argv) is bool(problems)
    # The GUI stops Start for the same mistakes, except the settings a job runs without.
    assert bool(option_errors(settings, [job])) is any(problem.option not in SETTINGS_LEFT_OUT for problem in problems)
    # Whatever the GUI lets through, the job it makes has no option left that its model cannot use.
    assert gui_session_config(settings).option_problems(has_ranges=False, streaming=False) == []


@pytest.mark.parametrize(
    ("model", "names", "refused"),
    [
        ("basicvsrpp", ["in.mp4"], True),
        ("ltx", ["in.mp4", "photo.png"], True),
        ("basicvsrpp", ["photo.png"], False),
        ("none", ["in.mp4"], False),
    ],
)
@pytest.mark.parametrize(
    ("option", "error"),
    [
        ({"upscale_model": "span"}, "error_auto_segments_upscale_model"),
        ({"frame_generation": "2x"}, "error_auto_segments_frame_generation"),
    ],
)
def test_restoring_only_scenes_with_mosaics_refuses_what_videos_with_ranges_refuse(model, names, refused, option, error):
    from jasna.locales import t

    settings = AppSettings(restoration_model=model, auto_segments=True, **option)

    assert (t(error) in option_errors(settings, [JobItem(path=Path(name)) for name in names])) is refused


def test_hand_set_ranges_and_restoring_only_scenes_with_mosaics_each_name_their_fix() -> None:
    from jasna.locales import t

    settings = AppSettings(auto_segments=True, upscale_model="span")
    jobs = [JobItem(path=Path("cut.mp4"), segments=(SegmentRange(1.0, 2.0),)), JobItem(path=Path("whole.mp4"))]

    assert option_errors(settings, jobs) == [
        t("error_ranges_with_upscale", files="cut.mp4"),
        t("error_auto_segments_upscale_model"),
    ]
