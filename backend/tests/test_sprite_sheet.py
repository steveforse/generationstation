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


def test_krea_is_not_stopped_while_a_request_is_being_answered(posted):
    broker, catalog, _store, tools = broker_for({"sprites": "ready"})
    settle(broker)  # Krea started for job-1
    catalog.plugins["sprites"].records["job-1"] = {"status": "done", "details": {}}
    broker.handling.add("job-2")  # the next job's answer is under way and may hand it Krea
    broker._release(set())
    assert tools.calls == [("start", {"model_id": "krea_2"})]
    broker.handling.clear()
    broker._release(set())
    assert tools.calls[-1] == ("stop", {"model_id": "krea_2"})


def test_a_model_left_by_an_ended_job_is_stopped_before_the_next_one_starts(posted):
    broker, catalog, store, tools = broker_for({"sprites": "ready"})
    settle(broker)  # Krea started for job-1
    catalog.plugins["sprites"].records["job-1"] = {"status": "done", "details": {}}
    store.jobs.append({"id": "job-2", "model_id": "sprites", "status": "running"})
    catalog.plugins["sprites"].records["job-2"] = {"status": "running", "details": {"needs": {"picture_model": {
        "model": "z_image"}}}}
    settle(broker)  # the same pass that sees job-1 ended answers job-2
    assert tools.calls[:3] == [("start", {"model_id": "krea_2"}), ("stop", {"model_id": "krea_2"}),
                               ("start", {"model_id": "z_image"})]


def test_a_running_krea_is_used_and_left_running(posted):
    broker, catalog, _store, tools = broker_for({"sprites": "ready", "krea_2": "ready"})
    settle(broker)
    catalog.plugins["sprites"].records["job-1"] = {"status": "done", "details": {}}
    time.sleep(0.05)
    settle(broker)
    assert tools.calls == [] and posted[0][2]["port"] == 8186


def test_a_job_lets_go_of_krea_before_a_looping_video_model_is_started(posted):
    broker, catalog, _store, tools = broker_for({"sprites": "ready"})
    catalog.runtimes["ltx"] = SimpleNamespace(name="LTX", port=8300, presets={})
    catalog.runtimes["h3"] = SimpleNamespace(name="H3", port=8190, presets={})
    looping = SimpleNamespace(roles={"frames": {"first": "first", "last": "last"}})
    catalog.plugins["ltx"], catalog.plugins["h3"] = Plugin(), Plugin()
    catalog.plugins["ltx"].video = catalog.plugins["h3"].video = looping
    catalog.plugins["krea_2"].video = catalog.plugins["z_image"].video = None
    settle(broker)  # Krea started for the job
    catalog.plugins["sprites"].records["job-1"] = {"status": "running", "details": {"needs": {"picture_model": {
        "model": "auto", "needs": ["video_loop"], "prefer": ["h3"], "release": ["krea_2"]}}}}
    settle(broker)
    assert tools.calls == [("start", {"model_id": "krea_2"}), ("stop", {"model_id": "krea_2"}), ("start", {"model_id": "h3"})]
    assert posted[-1][2]["model_id"] == "h3"


def test_a_refused_start_answers_with_the_reason(posted):
    broker, *_ = broker_for({"sprites": "ready"}, refuse={"krea_2"})
    settle(broker)
    assert posted[0][2] == {"error": "it would not fit."}


# ----- form and catalog --------------------------------------------------------------------------------------------------


def test_the_workflow_form_has_four_tabs_and_the_catalog_films_with_h3():
    entry, plugin = LINUX.runtimes["sprite_sheet"], LINUX.plugin("sprite_sheet")
    assert entry.workload == "workflow" and plugin.picture_model_jobs and plugin.image is None  # not on the Images page
    assert list(plugin.modes) == ["describe", "sprite", "redo", "recolour"]
    form = plugin.mode_inputs("describe", entry)
    assert list(form) == ["prompt", "body", "height", "motion", "layout", "palette", "palette_file", "walk_frames", "turned",
                          "colors", "seed"]
    assert form["motion"].options == ("walk", "video", "stand") and form["walk_frames"].show_when == {"motion": "video"}
    assert form["turned"].default == "right" and form["layout"].options == ("row", "ags") and form["height"].default == 48
    assert form["palette_file"].show_when == {"palette": "file"} and form["palette_file"].accept == ("palette", "image")
    assert plugin.check_inputs("describe", {"palette": "file"}, {}) == ["Add a palette file, or choose another palette."]
    assert plugin.check_inputs("describe", {"palette": "file"}, {"palette_file": ["palette"]}) == []
    assert plugin.check_inputs("sprite", {}, {}) == ["Add your sprite."]
    assert plugin.check_inputs("redo", {}, {}) == ["Add the sheet."]
    assert plugin.check_inputs("recolour", {"like": "#zz0000"}, {"sheet": ["s"]})[0].startswith("Give 'Only colours like'")
    assert plugin.check_inputs("recolour", {"like": "#a03020"}, {"sheet": ["s"]}) == []
    assert not plugin.modes["redo"].chat and plugin.modes["describe"].chat
    assert entry.presets["krea"].options["video_model"] == "minimax_h3"
    assert plugin.estimate(entry, entry.presets["krea"], {}, [0]) == (1, {})  # it holds no card; the models' own starts are
    assert plugin.script_path(entry).is_file()


# ----- filmed walks and turns (sprite_video.py) ----------------------------------------------------------------------------


@pytest.fixture
def video():
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import sprite_video
        yield sprite_video
    finally:
        sys.path.remove(str(WORKERS_DIR))


def figure(height=20, width=8, legs=0, far_in_front=False):
    """A small RGBA figure: a body, eyes and two legs `legs` pixels apart at the bottom, the far leg darker (on the left, or
    on the right when `far_in_front`)."""
    f = np.zeros((height, width + 2 * legs, 4), np.uint8)
    f[: height - 6, legs:legs + width] = (150, 110, 70, 255)
    f[2:4, legs + 2:legs + 4] = (40, 200, 60, 255)  # eyes
    near, far = (90, 60, 40, 255), (50, 30, 20, 255)
    f[height - 6:, legs:legs + 2] = near if far_in_front else far
    f[height - 6:, legs + width - 2 + legs:legs + width + legs] = far if far_in_front else near
    return f


def test_a_filmed_frame_is_read_back_on_the_sprites_grid_in_its_own_colours(video):
    still = figure()
    picture, grid = video.canvas(still)
    assert picture.size == (1280, 704) and grid["k"] * 20 <= 704 * 0.8
    noisy = np.asarray(picture).astype(int) + np.random.default_rng(1).integers(-12, 13, (704, 1280, 3))
    noisy[5:9, 5:9] = (20, 20, 20)  # a speck far from the figure
    back = video.pixelate(np.clip(noisy, 0, 255).astype(np.uint8), grid, video.colours_of(still))
    assert (video.crop(back) == still).all()  # same pixels, same colours, the speck gone


def test_one_walk_cycle_is_found_between_matching_silhouettes_and_sampled_evenly(video):
    # A cycle of six poses: one step, then the same outlines with the other leg in front.
    poses = [figure(legs=a, far_in_front=n >= 3) for n, a in enumerate((1, 2, 3, 1, 2, 3))]
    frames = []
    for n in range(90):
        f = np.zeros((24, 20, 4), np.uint8)
        pose = poses[n % 6] if 18 <= n < 72 else poses[0]
        f[24 - pose.shape[0]:, :pose.shape[1]] = pose
        frames.append(f)
    start, end = video.find_cycle(frames, shortest=4, longest=20)
    assert 18 <= start and end - start == 6  # the whole cycle, not one step (its outlines repeat after 3)
    picked = video.sample(frames, start, end, 3)
    assert len(picked) == 3 and picked[0] is frames[start] and picked[1] is frames[start + 2]


def test_the_walk_checks_name_a_walk_that_barely_moves_or_changes_size(video):
    still = figure()
    walking = [figure(legs=a) for a in (0, 1, 2, 3, 2, 1)]
    assert video.check_walk(walking, still, [4.0] * 6) == []
    assert video.check_walk([still] * 6, still) == ["barely moves"]
    assert any(w.startswith("changes size") for w in video.check_walk([figure(height=14, legs=a) for a in (0, 2)], still))
    assert video.check_walk(walking, still, [4, 9, 4, 9, 4, 9]) == ["sways sideways"]


def test_a_filmed_walk_becomes_a_standing_frame_and_the_cycle_for_each_direction(sprites):
    sheet, _ = sprites
    stand = [figure(width=6 + i) for i in range(5)]
    views = [[s, *[figure(width=6 + i, legs=a) for a in (1, 2, 1)]] for i, s in enumerate(stand)]
    result = sheet.assemble(views, "right", "row", None, None, ("standing", "walk 1", "walk 2", "walk 3"))
    assert result["sheet"].size == (result["cell"][0] * 4, result["cell"][1] * 8)
    assert (np.asarray(result["frames"]["W"][2]) == np.asarray(result["frames"]["E"][2])[:, ::-1]).all()


# ----- details, export, recolour --------------------------------------------------------------------------------------------


def test_a_sheet_carries_its_details_and_is_read_back_frame_by_frame(sprites, tmp_path):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "ags", stride=stride())
    info = sheet.sheet_info(result, seed=7, prompt="a knight")
    path = tmp_path / "sprites.png"
    sheet.save_sheet(result["sheet"], path, info)
    image, read, frames = sheet.read_sheet(path)
    assert read == info and image.size == result["sheet"].size and list(frames) == list(result["order"])
    assert (frames["E"][1] == sheet.crop(np.asarray(result["frames"]["E"][1]))).all()
    result["sheet"].save(tmp_path / "plain.png")
    with pytest.raises(sheet.SpriteError, match="not a sheet made by this workflow"):
        sheet.read_sheet(tmp_path / "plain.png")


def test_the_aseprite_json_has_every_frame_and_a_tag_per_direction(sprites):
    sheet, _ = sprites
    result = sheet.build(turnaround(), "right", "row", stride=stride())
    out = sheet.aseprite_json(sheet.sheet_info(result), "s.png", result["sheet"].size)
    w, h = result["cell"]
    assert len(out["frames"]) == 32 and out["frames"]["right 3"]["frame"] == {"x": 3 * w, "y": 2 * h, "w": w, "h": h}
    assert out["meta"]["frameTags"][2] == {"name": "right", "from": 8, "to": 11, "direction": "forward"}
    standing = sheet.build(turnaround(), "right", "row")
    out = sheet.aseprite_json(sheet.sheet_info(standing), "s.png", standing["sheet"].size)
    assert out["frames"]["up 0"]["frame"]["x"] == 4 * standing["cell"][0] and out["meta"]["frameTags"][4]["to"] == 4


def test_recolouring_turns_hues_only_where_asked_and_keeps_outlines(sprites):
    sheet, _ = sprites
    pixels = np.zeros((1, 4, 4), np.uint8)
    pixels[0] = [(200, 40, 40, 255), (60, 80, 200, 255), (20, 20, 22, 255), (0, 0, 0, 0)]  # red, blue, outline, clear
    turned = sheet.recolour(pixels, hue=120)
    r, g, b = turned[0, 0, :3].astype(int)
    assert g > r and g > b  # red turned to green
    assert (turned[0, 2] == pixels[0, 2]).all() and (turned[0, 3] == pixels[0, 3]).all()
    only = sheet.recolour(pixels, hue=120, like=(220, 30, 30))
    assert not (only[0, 0] == pixels[0, 0]).all() and (only[0, 1] == pixels[0, 1]).all()  # the blue stays
    grey = sheet.recolour(pixels, saturation=0)
    assert abs(int(grey[0, 0, 0]) - int(grey[0, 0, 1])) < 8


def test_a_filmed_frame_gets_its_outline_back_but_keeps_edge_colours_the_sprite_has():
    import sprite_video as sv
    ink, skin, red = (20, 18, 30), (220, 190, 160), (160, 30, 40)
    sprite = np.zeros((10, 12, 4), np.uint8)
    sprite[:, :] = (*skin, 255)
    sprite[0, :] = sprite[-1, :] = sprite[:, 0] = (*ink, 255)
    sprite[:, -1] = (*red, 255)  # a cape edge drawn without an outline
    outline = sv.outline_of(sprite)
    assert outline is not None and tuple(outline["colour"]) == ink
    filmed = sprite.copy()
    filmed[0, 3] = filmed[5, 0] = (*skin, 255)  # the outline blurred light where a limb moved
    filmed[4, 11] = (*red, 255)
    speck = np.zeros((12, 14, 4), np.uint8)
    speck[1:11, 1:13] = filmed
    speck[0, 4] = (*skin, 255)  # a one-pixel spur
    fixed = sv.restore_outline(speck, outline)
    assert tuple(fixed[1, 4, :3]) == ink and tuple(fixed[6, 1, :3]) == ink
    assert tuple(fixed[5, 12, :3]) == red
    assert fixed[0, 4, 3] == 0
    plain = np.zeros((6, 6, 4), np.uint8)
    plain[:, :] = (*skin, 255)
    assert sv.outline_of(plain) is None
    assert (sv.restore_outline(plain, None) == plain).all()
