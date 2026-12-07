"""The sprite sheet workflow: eight directions, standing or walking, from five-view turnarounds (workers/sprite_sheet.py), palettes, the prompts, the
picture-model broker that gets it a model, and its form and catalog entry."""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from generationstation import text_models
from generationstation.picture_models import PictureModelBroker
from generationstation.plugins.worker import WORKERS_DIR
from generationstation.runtimes import parse_catalog
from tests.test_text_models import Store, Tools, settle

ROOT = Path(__file__).resolve().parents[2]
LINUX = parse_catalog(json.loads((ROOT / "runtimes.linux.example.json").read_text(encoding="utf-8")))
WHITE = (255, 255, 255)


@pytest.fixture
def sprites():
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import sprite_sheet
        import sprite_sheet_worker
        yield sprite_sheet, sprite_sheet_worker
    finally:
        sys.path.remove(str(WORKERS_DIR))


def turnaround(touch=False):
    """Five 6x12 figures on white, each with its own colour, a 1-pixel eye and a 2x2 gap between arm and body; the side view
    (the third) has a nose on its right. `touch` joins the first two with a one-pixel hand."""
    pixels = np.full((16, 50, 3), 255, np.uint8)
    for index, x in enumerate(range(3, 48, 9)):
        pixels[2:14, x:x + 6] = (40 * index + 20, 60, 90)
        pixels[6:8, x + 2:x + 4] = WHITE  # a closed gap: cleared
        pixels[3, x + 1] = WHITE  # a one-pixel gap: cleared too
    pixels[4, 26] = (200, 0, 0)  # the side view's nose
    if touch:
        pixels[10, 9:12] = (20, 60, 90)
    return Image.fromarray(pixels)


def test_the_background_and_closed_gaps_clear_and_the_figure_stays(sprites):
    sheet, _ = sprites
    rgba = sheet.clear_background(np.asarray(turnaround()))
    assert rgba[0, 0, 3] == 0 and rgba[6, 5, 3] == 0 and rgba[6, 6, 3] == 0  # the border and a gap
    assert rgba[3, 4, 3] == 0 and rgba[5, 3, 3] == 255  # a lone pixel of background, and the figure


def frame(result, direction, step=0):
    return np.asarray(result["frames"][direction][step])


def test_five_figures_become_eight_directions_with_the_turned_views_mirrored(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "row")
    assert result["cell"] == (7, 12) and result["sheet"].size == (56, 12) and result["order"] == sheet.DIRECTIONS
    assert result["steps"] == ("standing",) and result["height"] == 12
    assert frame(result, "E")[2, 5, 0] == 200  # the nose, on the right as drawn
    assert (frame(result, "W") == frame(result, "E")[:, ::-1]).all() and (frame(result, "SW") == frame(result, "SE")[:, ::-1]).all()
    assert (frame(result, "NW") == frame(result, "NE")[:, ::-1]).all()
    left = sheet.build(turnaround(), "left", "row")
    assert frame(left, "W")[2, 5, 0] == 200  # drawn facing left: the side view as drawn is the left one


def test_the_ags_order_is_down_left_right_up_then_the_diagonals(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "ags")
    assert result["order"] == ("S", "W", "E", "N", "SE", "NE", "SW", "NW")
    assert (np.asarray(result["sheet"])[:, 14:21] == frame(result, "E")).all()


def stride():
    """The turnaround mid-stride: each figure's legs spread one pixel to the left and the right, and a mark on the front
    view's left leg so its mirror can be told apart."""
    pixels = np.asarray(turnaround()).copy()
    for x in range(3, 48, 9):
        colour = pixels[10, x + 1].copy()
        pixels[10:14, x - 1] = colour
        pixels[10:14, x + 6] = colour
    pixels[12, 2] = (0, 200, 0)
    return Image.fromarray(pixels)


def test_a_walk_is_four_frames_a_direction_in_rows_with_the_other_stride_mirrored_facing_the_viewer(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "row", stride=stride())
    assert result["steps"] == ("standing", "stride", "standing", "other stride")
    width, height = result["cell"]
    assert width % 2 == 1 and result["sheet"].size == (4 * width, 8 * height)  # a row per direction
    assert (frame(result, "S", 0) == frame(result, "S", 2)).all()
    assert (frame(result, "S", 3) == frame(result, "S", 1)[:, ::-1]).all()  # front: the other leg forward
    assert (frame(result, "N", 3) == frame(result, "N", 1)[:, ::-1]).all()
    assert (frame(result, "E", 3) == frame(result, "E", 1)).all()  # side: the same stride again
    assert (frame(result, "W", 1) == frame(result, "E", 1)[:, ::-1]).all()
    standing, striding = frame(result, "S", 0), frame(result, "S", 1)
    assert np.flatnonzero(standing[0, :, 3])[0] == np.flatnonzero(striding[0, :, 3])[0]  # the head stays put


def test_a_height_scales_the_tallest_standing_view_to_exactly_that(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "row", stride=stride(), height=18)
    assert result["height"] == 18 and result["cell"][1] == 18
    assert sheet.scale(np.zeros((12, 6, 4), np.uint8), 1.5).shape == (18, 9, 4)


def test_a_palette_moves_every_colour_to_its_nearest_and_keeps_the_background_clear(sprites):
    sheet, _ = sprites
    ega = sheet.PALETTES["ega"]()
    assert len(ega) == 16 and tuple(ega[6]) == (170, 85, 0) and tuple(ega[9]) == (85, 85, 255)
    result = sheet.build(turnaround(), "right", "row", palette=ega)
    pixels = np.asarray(result["sheet"])
    used = {tuple(c) for c in pixels[pixels[:, :, 3] > 0][:, :3]}
    assert used <= {tuple(c) for c in ega} and (pixels[:, :, 3] == 0).any()


def test_the_vga_palette_is_the_bioss_default(sprites):
    sheet, _ = sprites
    vga = sheet.vga_palette()
    assert vga.shape == (256, 3) and (vga[:16] == sheet.PALETTES["ega"]()).all()
    assert [tuple(vga[i]) for i in (31, 32, 40, 56, 104, 248)] == [(255, 255, 255), (0, 0, 255), (255, 0, 0), (125, 125, 255),
                                                                 (0, 0, 113), (0, 0, 0)]


def test_palette_files_are_read_in_every_format(sprites, tmp_path):
    sheet, _ = sprites
    want = [(0, 0, 0), (255, 128, 0), (16, 32, 48)]
    (tmp_path / "a.gpl").write_text("GIMP Palette\nName: Test\nColumns: 3\n#\n  0   0   0\tBlack\n255 128   0 Orange\n 16  32  48\n")
    (tmp_path / "a.hex").write_text("000000\nff8000\n#102030\n")
    (tmp_path / "jasc.pal").write_text("JASC-PAL\n0100\n3\n0 0 0\n255 128 0\n16 32 48\n")
    entries = b"".join(bytes(c) + b"\x00" for c in want)
    data = b"\x00\x03" + len(want).to_bytes(2, "little") + entries
    data = b"PAL data" + (len(data)).to_bytes(4, "little") + data
    (tmp_path / "riff.pal").write_bytes(b"RIFF" + len(data).to_bytes(4, "little") + data)
    swatches = np.array([[want[0], want[1]], [want[2], want[0]]], np.uint8)
    Image.fromarray(swatches).save(tmp_path / "swatches.png")
    for name in ("a.gpl", "a.hex", "jasc.pal", "riff.pal", "swatches.png"):
        assert [tuple(c) for c in sheet.read_palette(tmp_path / name)] == want, name
    (tmp_path / "one.hex").write_text("000000\n")
    with pytest.raises(sheet.SpriteError, match="2 to 256 colours"):
        sheet.read_palette(tmp_path / "one.hex")


def test_touching_figures_are_split_at_their_thinnest_column(sprites):
    sheet, _ = sprites
    found = sheet.figures(sheet.clear_background(np.asarray(turnaround(touch=True))), count=5)
    assert len(found) == 5 and found[0].shape[1] <= 8


def test_a_turnaround_without_five_figures_is_refused_with_advice(sprites):
    sheet, _ = sprites
    pixels = np.full((16, 50, 3), 255, np.uint8)
    pixels[2:14, 10:16] = (20, 60, 90)
    with pytest.raises(sheet.SpriteError, match="drew 1 figures standing.*Try another seed"):
        sheet.build(Image.fromarray(pixels))


def test_the_prompts_ask_for_the_five_views_facing_right_standing_or_mid_stride(sprites):
    _, worker = sprites
    prompt = worker.turnaround_prompt("  A tall mummy  ", "realistic")
    assert prompt.startswith("low resolution 8-bit pixel art character turnaround sheet, white background\n\nA tall mummy Realistic")
    assert "same height, standing: front view, three-quarter front view, side profile view, three-quarter back view, back view" in prompt
    assert prompt.endswith("The turned views face to the right.")
    assert "same height, walking mid-stride with one leg far forward" in worker.turnaround_prompt("A mummy", "realistic", "walk")


def test_the_picture_is_sized_for_the_height_with_the_finest_lora_that_keeps_it_512_high(sprites):
    _, worker = sprites
    assert worker.picture_size(48) == ("64", 1344, 832)
    assert worker.picture_size(90) == ("128", 1344, 752)
    assert worker.picture_size(20) == ("32", 1344, 768)
    assert all(512 <= worker.picture_size(h)[2] <= 1024 for h in range(16, 121))


# ----- the picture-model broker ------------------------------------------------------------------------------------------


class Plugin:
    def __init__(self, image=None, asks=False):
        self.image, self.picture_model_jobs, self.records = image, asks, {}

    def job_status(self, runtime, job_id):
        return self.records.get(job_id)

    def output_dir(self, runtime):
        return Path(f"/out/{runtime.name}")


def broker_for(states, refuse=()):
    pixel = SimpleNamespace(options={"pixel_loras": "/loras"})
    plain = SimpleNamespace(options={})
    picture = SimpleNamespace(traces=False)
    catalog = SimpleNamespace(
        runtimes={"sprites": SimpleNamespace(name="Sprite sheet", port=8188, presets={}),
                  "z_image": SimpleNamespace(name="Z-Image", port=8182, presets={"zimage": plain}),
                  "krea_2": SimpleNamespace(name="Krea 2 Turbo", port=8186, presets={"turbo": pixel})},
        plugins={"sprites": Plugin(asks=True), "z_image": Plugin(picture), "krea_2": Plugin(picture)})
    catalog.plugin = catalog.plugins.__getitem__
    store = Store(states, [{"id": "job-1", "model_id": "sprites", "status": "running"}])
    catalog.plugins["sprites"].records["job-1"] = {"status": "running", "details": {"needs": {"picture_model": {"model": "auto", "needs": ["pixel_art"]}}}}
    tools = Tools(store, refuse)
    return PictureModelBroker(store, catalog, tools, log=lambda *_: None), catalog, store, tools


@pytest.fixture
def posted(monkeypatch):
    sent = []
    monkeypatch.setattr(text_models, "_post", lambda port, job_id, value, name: sent.append((port, job_id, value, name)) or (200, {}))
    return sent


def test_a_pixel_art_job_gets_krea_started_for_it_and_stopped_after(posted):
    broker, catalog, _store, tools = broker_for({"sprites": "ready", "z_image": "ready"})
    settle(broker)
    assert tools.calls == [("start", {"model_id": "krea_2"})]  # Z-Image runs, but draws no pixel art
    assert posted == [(8188, "job-1", {"model_id": "krea_2", "name": "Krea 2 Turbo", "port": 8186, "output_dir": "/out/Krea 2 Turbo"}, "picture_model")]
    catalog.plugins["sprites"].records["job-1"] = {"status": "done", "details": {}}
    settle(broker)
    assert tools.calls[-1] == ("stop", {"model_id": "krea_2"})


def test_a_running_krea_is_used_and_left_running(posted):
    broker, catalog, _store, tools = broker_for({"sprites": "ready", "krea_2": "ready"})
    settle(broker)
    catalog.plugins["sprites"].records["job-1"] = {"status": "done", "details": {}}
    time.sleep(0.05)
    settle(broker)
    assert tools.calls == [] and posted[0][2]["port"] == 8186


def test_a_refused_start_answers_with_the_reason(posted):
    broker, *_ = broker_for({"sprites": "ready"}, refuse={"krea_2"})
    settle(broker)
    assert posted[0][2] == {"error": "it would not fit."}


# ----- form and catalog --------------------------------------------------------------------------------------------------


def test_the_workflow_form_and_catalog_entry():
    entry, plugin = LINUX.runtimes["sprite_sheet"], LINUX.plugin("sprite_sheet")
    assert entry.workload == "workflow" and plugin.picture_model_jobs and plugin.image is None  # not on the Images page
    form = plugin.mode_inputs(None, entry)
    assert list(form) == ["prompt", "body", "height", "motion", "layout", "palette", "palette_file", "turned", "colors", "seed"]
    assert form["turned"].default == "right" and form["layout"].options == ("row", "ags") and form["height"].default == 48
    assert form["palette_file"].show_when == {"palette": "file"} and form["palette_file"].accept == ("palette", "image")
    assert plugin.check_inputs(None, {"palette": "file"}, {}) == ["Add a palette file, or choose another palette."]
    assert plugin.check_inputs(None, {"palette": "file"}, {"palette_file": ["palette"]}) == []
    assert plugin.estimate(entry, entry.presets["krea"], {}, [0]) == (1, {})  # it holds no card; Krea's own start is checked
    assert plugin.script_path(entry).is_file()
