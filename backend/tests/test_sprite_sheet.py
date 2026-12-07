"""The sprite sheet workflow: eight directions from a five-view turnaround (workers/sprite_sheet.py), the turnaround prompt, the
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


def test_five_figures_become_eight_directions_with_the_turned_views_mirrored(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "row")
    assert result["cell"] == (8, 12) and result["sheet"].size == (64, 12) and result["order"] == sheet.DIRECTIONS
    frames = {d: np.asarray(image) for d, image in result["frames"].items()}
    assert frames["E"][2, 6, 0] == 200  # the nose, on the right as drawn (a 6-wide figure from column 1 of 8)
    assert (frames["W"] == frames["E"][:, ::-1]).all() and (frames["SW"] == frames["SE"][:, ::-1]).all()
    assert (frames["NW"] == frames["NE"][:, ::-1]).all()
    left = sheet.build(turnaround(), "left", "row")["frames"]
    assert np.asarray(left["W"])[2, 6, 0] == 200  # drawn facing left: the side view as drawn is the left one


def test_the_ags_order_is_down_left_right_up_then_the_diagonals(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "ags")
    assert result["order"] == ("S", "W", "E", "N", "SE", "NE", "SW", "NW")
    assert (np.asarray(result["sheet"])[:, 16:24] == np.asarray(result["frames"]["E"])).all()


def test_touching_figures_are_split_at_their_thinnest_column(sprites):
    sheet, _ = sprites
    found = sheet.figures(sheet.clear_background(np.asarray(turnaround(touch=True))), count=5)
    assert len(found) == 5 and found[0].shape[1] <= 8


def test_a_turnaround_without_five_figures_is_refused_with_advice(sprites):
    sheet, _ = sprites
    pixels = np.full((16, 50, 3), 255, np.uint8)
    pixels[2:14, 10:16] = (20, 60, 90)
    with pytest.raises(sheet.SpriteError, match="drew 1 figures.*Try another seed"):
        sheet.build(Image.fromarray(pixels))


def test_the_prompt_asks_for_the_five_views_facing_right_with_the_body_wanted(sprites):
    _, worker = sprites
    prompt = worker.turnaround_prompt("  A tall mummy  ", "realistic")
    assert prompt.startswith("low resolution 8-bit pixel art character turnaround sheet, white background\n\nA tall mummy Realistic")
    assert "front view, three-quarter front view, side profile view, three-quarter back view, back view" in prompt
    assert prompt.endswith("The turned views face to the right.")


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
    assert list(form) == ["prompt", "body", "size", "layout", "turned", "colors", "seed"]
    assert form["turned"].default == "right" and form["layout"].options == ("row", "ags")
    assert plugin.estimate(entry, entry.presets["krea"], {}, [0]) == (1, {})  # it holds no card; Krea's own start is checked
    assert plugin.script_path(entry).is_file()
