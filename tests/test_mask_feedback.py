# SPDX-FileCopyrightText: Kruk2 and contributors
# SPDX-License-Identifier: AGPL-3.0-only

from __future__ import annotations

import io
import json
import zipfile

import pytest
from PIL import Image

from factories import scheduled_after_ids, tk_event
from jasna.gui import mask_feedback
from jasna.gui.preview_canvas import PREVIEW_ZOOM_STEP, image_to_canvas


def test_triangle_mask_fills_interior():
    mask = mask_feedback.polygons_to_mask(
        [((10, 10), (100, 10), (10, 100))], (200, 150)
    )
    assert mask.size == (200, 150)
    assert mask.getpixel((20, 20)) == 255
    assert mask.getpixel((150, 100)) == 0
    assert set(mask.getdata()) <= {0, 255}


def test_multiple_polygons_union():
    mask = mask_feedback.polygons_to_mask(
        [((0, 0), (10, 0), (10, 10), (0, 10)), ((50, 50), (60, 50), (60, 60), (50, 60))],
        (100, 100),
    )
    assert mask.getpixel((5, 5)) == 255
    assert mask.getpixel((55, 55)) == 255
    assert mask.getpixel((30, 30)) == 0


def test_too_few_points_rejected():
    with pytest.raises(ValueError):
        mask_feedback.polygons_to_mask([((0, 0), (10, 10))], (100, 100))


def test_encode_submission_zip_round_trip():
    frame = Image.new("RGB", (64, 36), (200, 30, 30))
    mask = Image.new("L", (64, 36), 0)
    payload = mask_feedback.encode_submission(
        frame, mask, mask_feedback.build_meta("v", "m", 64, 36)
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert sorted(archive.namelist()) == ["frame.jpg", "mask.png", "meta.json"]
        assert json.loads(archive.read("meta.json"))["frame_width"] == 64
        restored_mask = Image.open(io.BytesIO(archive.read("mask.png")))
        assert restored_mask.size == (64, 36)


def test_seal_produces_opaque_blob():
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric.x25519 import (
        X25519PrivateKey,
        X25519PublicKey,
    )
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    import base64

    private = X25519PrivateKey.generate()
    public_b64 = base64.b64encode(
        private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
    ).decode()

    payload = b"secret payload" * 100
    blob = mask_feedback.seal(payload, public_b64)
    assert payload not in blob
    assert blob != mask_feedback.seal(payload, public_b64)

    ephemeral_public = X25519PublicKey.from_public_bytes(blob[:32])
    key = HKDF(
        algorithm=hashes.SHA256(), length=32, salt=None, info=b"jasna-mask-feedback-v1"
    ).derive(private.exchange(ephemeral_public))
    assert AESGCM(key).decrypt(blob[32:44], blob[44:], None) == payload


def test_upload_worker_posts_sealed_blob(monkeypatch):
    recorded = {}

    def fake_post(url, data, headers, timeout):
        recorded.update(url=url, data=data, headers=headers, timeout=timeout)

    monkeypatch.setattr(mask_feedback, "_post", fake_post)
    worker = mask_feedback.MaskFeedbackWorker()
    frame = Image.new("RGB", (32, 32))
    worker.upload(frame, (((1, 1), (20, 1), (20, 20)),), "rfdetr-v5", "0.7.2")

    event = worker.events.get(timeout=10)
    assert isinstance(event, mask_feedback.FeedbackUploadFinished)
    assert event.ok
    assert len(recorded["data"]) > 32 + 12 + 16


def test_upload_worker_reports_failure(monkeypatch):
    def failing_post(url, data, headers, timeout):
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(mask_feedback, "_post", failing_post)
    worker = mask_feedback.MaskFeedbackWorker()
    worker.upload(Image.new("RGB", (16, 16)), (((0, 0), (8, 0), (8, 8)),), "m", "v")

    event = worker.events.get(timeout=10)
    assert not event.ok
    assert "endpoint down" in event.message


def _click_image(dialog, image_x, image_y):
    x, y = image_to_canvas(image_x, image_y, view=dialog._canvas.transform())
    dialog._on_press(tk_event(x=round(x), y=round(y)))


def test_dialog_draws_and_submits_polygons(tk_root):
    tk_root.update()
    submitted = {}
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root,
        Image.new("RGB", (640, 360), (40, 40, 40)),
        on_submit=lambda polygons: submitted.update(polygons=polygons),
    )
    tk_root.update()
    assert dialog._submit_btn.cget("state") == "disabled"

    for point in ((100, 100), (200, 100), (200, 200)):
        _click_image(dialog, *point)
    dialog._close_draft()
    tk_root.update()
    assert len(dialog._polygons) == 1
    assert dialog._submit_btn.cget("state") == "normal"

    for point in ((300, 100), (400, 100), (400, 200), (300, 200)):
        _click_image(dialog, *point)

    dialog._submit()
    assert len(submitted["polygons"]) == 2
    for polygon in submitted["polygons"]:
        for x, y in polygon:
            assert 0 <= x <= 640 and 0 <= y <= 360


def test_dialog_undo_and_erase(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    for point in ((100, 100), (200, 100), (200, 200)):
        _click_image(dialog, *point)
    assert len(dialog._draft) == 3
    dialog._undo_point()
    assert len(dialog._draft) == 2
    dialog._close_draft()
    assert dialog._polygons == [] and len(dialog._draft) == 2

    _click_image(dialog, 240, 240)
    dialog._close_draft()
    dialog._erase_all()
    assert dialog._polygons == [] and dialog._draft == []
    assert dialog._submit_btn.cget("state") == "disabled"
    dialog._cancel()


def test_dialog_close_hits_first_vertex(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    for point in ((100, 100), (200, 100), (200, 200)):
        _click_image(dialog, *point)
    _click_image(dialog, 100.5, 100.5)
    assert len(dialog._polygons) == 1
    assert dialog._draft == []
    dialog._cancel()


def test_dialog_click_outside_frame_snaps_to_edge(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    dialog._on_press(tk_event(x=0, y=0))
    assert dialog._draft == [(0.0, 0.0)]
    dialog._cancel()


def test_dialog_zoom_keeps_clicks_on_the_frame_and_resets(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()

    dialog.event_generate("<KeyPress-plus>")
    dialog.event_generate("<KeyPress-plus>")
    _click_image(dialog, 300, 200)
    assert dialog._canvas.view.zoom == pytest.approx(1 + 2 * PREVIEW_ZOOM_STEP)
    assert dialog._draft[0] == pytest.approx((300, 200), abs=2)

    dialog.event_generate("<KeyPress-0>")
    assert dialog._canvas.view.is_reset
    dialog._cancel()


def test_dialog_hide_shapes_toggle(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    for point in ((100, 100), (200, 100), (200, 200)):
        _click_image(dialog, *point)
    dialog._close_draft()
    visible_items = len(dialog._canvas.find_all())

    dialog._toggle_shapes()
    assert dialog._shapes_hidden
    assert len(dialog._canvas.find_all()) < visible_items
    from jasna.locales import t
    assert dialog._hide_btn.cget("text") == t("mask_editor_show_shapes")
    assert dialog._submit_btn.cget("state") == "normal"

    dialog._toggle_shapes()
    assert not dialog._shapes_hidden
    assert len(dialog._canvas.find_all()) == visible_items
    dialog._cancel()


def _shown_pixel_at(dialog, image_x: float, image_y: float) -> tuple[int, ...]:
    """RGB the dialog shows at a point of the frame."""
    canvas = dialog._canvas
    (item,) = [item for item in canvas.find_all() if canvas.type(item) == "image"]
    left, top = canvas.coords(item)
    x, y = image_to_canvas(image_x, image_y, view=canvas.transform())
    return tuple(int(value) for value in canvas.tk.call(canvas.itemcget(item, "image"), "get", round(x - left), round(y - top)))


def test_dialog_alpha_slider_sets_how_strongly_shapes_tint_the_frame(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    for point in ((100, 100), (200, 100), (200, 200)):
        _click_image(dialog, *point)
    dialog._close_draft()

    tints = []
    for alpha in (0.0, 0.35, 0.8):
        dialog._on_alpha(alpha)
        dialog._canvas.redraw()
        tints.append(_shown_pixel_at(dialog, 180, 120))

    assert tints[0] == (0, 0, 0)
    assert sum(tints[0]) < sum(tints[1]) < sum(tints[2])
    dialog._cancel()


def test_click_above_canvas_snaps_point_to_top_edge(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    tk_root.update()
    canvas_x = dialog._canvas.winfo_rootx()
    canvas_y = dialog._canvas.winfo_rooty()
    inside_x, _ = image_to_canvas(320, 0, view=dialog._canvas.transform())

    dialog._on_global_press(
        tk_event(
            widget=dialog, x_root=canvas_x + round(inside_x), y_root=canvas_y - 40
        )
    )
    assert len(dialog._draft) == 1
    assert dialog._draft[0][1] == 0.0

    dialog._on_global_press(
        tk_event(
            widget=dialog._submit_btn._canvas,
            x_root=canvas_x + 10,
            y_root=canvas_y + 10,
        )
    )
    assert len(dialog._draft) == 1
    dialog._cancel()


def test_closing_the_dialog_cancels_its_pending_redraw(tk_root):
    tk_root.update()
    dialog = mask_feedback.MaskSuggestDialog(
        tk_root, Image.new("RGB", (640, 360)), on_submit=lambda polygons: None
    )
    dialog._on_alpha(0.5)
    pending = dialog._alpha_after

    dialog._cancel()

    assert pending not in scheduled_after_ids(tk_root)
