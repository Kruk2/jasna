# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

"""Old settings.json presets (PyNvVideoCodec-era) must survive loading: unknown
fields dropped, encoder custom args translated to hevc_nvenc names."""
import pytest

from jasna.gui.models import AppSettings, _migrate_preset_dict
from jasna.media.encoder_settings import parse_encoder_settings


def test_unknown_fields_are_dropped():
    old = {"codec": "hevc", "encoder_cq": 22, "pynv_preset": "P7"}
    migrated = _migrate_preset_dict(old)
    settings = AppSettings(**migrated)
    assert settings.encoder_cq == 22
    assert "pynv_preset" not in migrated


@pytest.mark.parametrize(
    ("legacy", "canonical"),
    [
        ("HEVC", "hevc"), ("h265", "hevc"), ("H.265", "hevc"),
        ("H264", "h264"), ("H.264", "h264"), ("avc", "h264"),
        ("AV1", "av1"), ("av01", "av1"),
    ],
)
def test_legacy_codec_spellings_normalized(legacy, canonical):
    assert AppSettings(**_migrate_preset_dict({"codec": legacy})).codec == canonical


def test_unknown_codec_falls_back_to_hevc():
    assert _migrate_preset_dict({"codec": "vp9"})["codec"] == "hevc"


def test_custom_cq_moves_to_literal_preset_field():
    migrated = _migrate_preset_dict(
        {
            "codec": "h264",
            "encoder_cq": 28,
            "encoder_custom_args": "cq=22,rc-lookahead=32",
        }
    )

    assert migrated["encoder_cq"] == 22
    assert parse_encoder_settings(migrated["encoder_custom_args"]) == {
        "rc-lookahead": 32
    }


def test_amf_quality_alias_moves_to_literal_preset_field():
    migrated = _migrate_preset_dict(
        {
            "codec": "av1",
            "encoder_custom_args": "qvbr_quality_level=31,g=120",
        }
    )

    assert migrated["encoder_cq"] == 31
    assert parse_encoder_settings(migrated["encoder_custom_args"]) == {"g": 120}


def test_unreadable_custom_args_are_kept_with_a_warning(caplog):
    migrated = _migrate_preset_dict({"encoder_custom_args": "not==valid,,=x"})

    assert migrated["encoder_custom_args"] == "not==valid,,=x"
    assert "unreadable custom encoder settings" in caplog.text


@pytest.mark.parametrize(("less_overlap", "overlap"), [(True, 17), (False, 33), (None, 17)])
def test_the_old_less_overlap_switch_becomes_the_matching_ltx_overlap(less_overlap, overlap):
    old = {} if less_overlap is None else {"ltx_less_overlap": less_overlap}

    assert AppSettings(**_migrate_preset_dict(old)).ltx_overlap == overlap


def test_presets_saved_before_frame_generation_load_with_it_off():
    assert AppSettings(**_migrate_preset_dict({"codec": "hevc", "retarget_high_fps": True})).frame_generation == "none"


@pytest.mark.parametrize(("saved", "mode"), [(True, "on"), (False, "auto"), ("off", "off")])
def test_the_old_reduce_to_30_fps_switch_becomes_a_mode(saved, mode):
    assert AppSettings(**_migrate_preset_dict({"retarget_high_fps": saved})).retarget_high_fps == mode


@pytest.mark.parametrize(("saved", "routing"), [({"ltx_auto_split": False}, False), ({"ltx_auto_split": True}, True), ({}, True)])
def test_a_saved_routing_choice_is_kept_and_presets_without_one_route(saved, routing):
    assert AppSettings(**_migrate_preset_dict({"restoration_model": "ltx", **saved})).ltx_auto_split is routing


@pytest.mark.parametrize(("saved", "previous"), [({"ltx_previous_models": True}, True), ({}, False)])
def test_presets_saved_before_the_previous_models_switch_use_the_current_models(saved, previous):
    assert AppSettings(**_migrate_preset_dict({"restoration_model": "ltx", **saved})).ltx_previous_models is previous


@pytest.mark.parametrize(
    ("model", "previous"), [("distilled4", True), ("distilled", False), ("undistilled", False), ("distilled1", False)]
)
def test_the_old_previous_models_switch_stays_only_on_models_with_an_older_release(model, previous):
    saved = {"restoration_model": "ltx", "ltx_model": model, "ltx_previous_models": True}

    assert AppSettings(**_migrate_preset_dict(saved)).ltx_previous_models is previous
