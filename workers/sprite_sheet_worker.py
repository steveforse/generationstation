"""Sprite sheet workflow: pixel-art characters in eight directions, standing or walking, on one transparent sheet.

It draws and films nothing itself. A job asks the host for the models it needs (job.need("picture_model"), answered by
PictureModelBroker, which starts a model if it is not running and stops it afterwards if it started it):

- describe: Krea 2 (pixel-art LoRAs) draws a five-view turnaround from a description. A walk is either a second turnaround
  mid-stride with the same seed (quick: four frames, the side views reusing one stride), or filmed: H3 films each standing
  view walking on the spot (sprite_video.py), and the clips become a few frames of one real cycle per view.
- sprite: from a person's own sprite of one view. H3 films it turning on the spot; the other views are frames of that turn,
  each in the sprite's own colours. Then, for a walk, H3 films each view walking.
- redo: one direction of a finished sheet drawn again (a new turn from a good view) and/or walked again (a new clip), and
  its mirror image on the other side to match.
- recolour: a finished sheet with its colours changed in OKLab (a hue turn, colourfulness, lightness), all colours or only
  those like a given one, outlines kept.

Every sheet carries its details in a PNG text chunk (sprite_sheet.save_sheet), which redo and recolour read back, and comes
with an Aseprite-style JSON of its frames and one tag per direction. Uses no graphics card itself; runs in the picture
worker's environment (numpy, Pillow, PyAV).
"""
import json
import random
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import sprite_video as sv
from gs_worker import JobCancelled, serve
from PIL import Image
from sprite_sheet import (
    DIRECTIONS,
    LAYOUTS,
    PALETTES,
    TURNAROUND,
    WORDS,
    SpriteError,
    _views,
    aseprite_json,
    assemble,
    clear_background,
    figures,
    lay_out,
    read_palette,
    read_sheet,
    recolour,
    save_sheet,
    sheet_info,
)

BODY = {
    "realistic": "Realistic adult human proportions, about 7.5 heads tall, small head, long arms and legs. Not chibi, not cartoon, "
                 "not big-headed.",
    "stylised": "Stylised game-character proportions, a slightly large head.",
}
POSE = {
    "stand": "standing",
    "walk": "walking mid-stride with one leg far forward and the other far back, arms swinging",
}
MOTIONS = ("walk", "video", "stand")
BLOCK = {"128": 8, "64": 16, "32": 32}  # picture pixels per sprite pixel for each pixel-art LoRA
MARGIN = 4  # sprite pixels of picture above the figures' height: they fill all but about two
TWIN = {"E": "W", "W": "E", "SE": "SW", "SW": "SE", "NE": "NW", "NW": "NE"}


def turnaround_prompt(description, body, pose="stand"):
    return ("low resolution 8-bit pixel art character turnaround sheet, white background\n\n"
            f"{description.strip()} {BODY[body]}\n\n"
            "Five full body views of the same character in one row, left to right, evenly spaced with space between them, same "
            f"height, {POSE[pose]}: " + ", ".join(f"{view} view" for view in TURNAROUND[:2]) + ", side profile view, "
            + ", ".join(f"{view} view" for view in TURNAROUND[3:]) + ". The turned views face to the right.")


def picture_size(height):
    """The pixel-art LoRA and picture size whose figures come out about `height` pixels tall: the finest LoRA that keeps the
    picture at least 512 pixels high (smaller pictures draw worse)."""
    grid = "128" if height >= 60 else "64" if height >= 28 else "32"
    return grid, 1344, (height + MARGIN) * BLOCK[grid]


def facing(direction):
    """How a direction is said in a video prompt."""
    side = "right" if "E" in direction else "left"
    return {"S": "facing the viewer", "N": "facing away from the viewer, seen from behind"}.get(direction) or (
        f"facing {side}, seen from the side" if len(direction) == 1 else
        f"facing diagonally toward the viewer and to the {side}" if direction[0] == "S" else
        f"facing diagonally away from the viewer and to the {side}, seen at an angle from behind")


def _who(description):
    description = (description or "").strip().rstrip(".")
    return f"The character ({description})" if description else "The character"


STEADY = ("Even flat lighting: both arms and both legs keep the same colours, no dark shading on the far limbs. Static camera, "
          "flat plain white background, no scenery, no shadow, crisp blocky pixel art.")


def walk_prompt(description, direction):
    return (f"Pixel art video game sprite animation. {_who(description)} walks in place on the spot, {facing(direction)}, in a "
            "steady looping walk cycle: the left leg steps forward and back, then the right leg, and the arms swing with each "
            f"step. It does not move across the frame. {STEADY}")


def turn_prompt(description, start):
    circle = ("from facing right it turns to face the viewer, then left, then away from the viewer, then back to facing right"
              if start == "side" else
              "from facing the viewer it turns to face right, then away from the viewer, then left, then back to facing the "
              "viewer")
    return (f"Pixel art video game sprite turnaround animation. {_who(description)} stands still with arms at its sides and "
            f"slowly turns on the spot, rotating a full circle: {circle}. Only the body rotates; it does not walk or move "
            f"across the frame. {STEADY}")


# ----- talking to the models ------------------------------------------------------------------------------------------

def _call(method, url, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def _run(job, model, inputs, name, what):
    """Have a model make one result; (its folder, its record). The caller removes the folder."""
    base = f"http://127.0.0.1:{model['port']}"
    sub_job = f"{job.job_id[:40]}-{name}"
    status, body = _call("POST", f"{base}/generate", {"job_id": sub_job, "inputs": inputs})
    if status != 202:
        raise RuntimeError(f"{model['name']} did not take the job: {(body or {}).get('error') or status}")
    folder = Path(model["output_dir"]) / sub_job
    try:
        while True:
            if job.cancel_requested:
                _call("POST", f"{base}/jobs/{sub_job}/cancel", {})
                raise JobCancelled()
            status, record = _call("GET", f"{base}/jobs/{sub_job}")
            if status != 200:
                raise RuntimeError(f"{model['name']} lost the job (HTTP {status}).")
            if record["status"] == "done":
                return folder, record
            if record["status"] in ("failed", "cancelled"):
                raise RuntimeError(f"{model['name']}: {record.get('error') or record['status']}")
            if record.get("progress"):
                job.report(f"{what}: {record['progress']}")
            time.sleep(1)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def draw(job, model, inputs, name, what):
    """Have the picture model draw one turnaround; its true-size picture (PIL), with the model's own folder removed."""
    folder, record = _run(job, model, inputs, name, f"Drawing {what}")
    try:
        names = [output["name"] for output in record.get("outputs") or []]
        small = next(n for n in names if n.startswith("pixel-art-") and n.rsplit("-", 1)[-1][:-4].count("x") == 1)
        picture = Image.open(folder / small)
        picture.load()
        return picture
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # the picture model's own copy; this job keeps what it needs


def film(job, model, figure, prompt, seed, name, what):
    """Have the video model film the figure (RGBA array) from and back to the same still: (RGB frames, the grid)."""
    picture, grid = sv.canvas(figure)
    work = job.dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    still = work / f"{name}.png"
    picture.save(still)
    inputs = {"mode": "frames", "prompt": prompt, "shape": "match picture", "resolution": "custom", "width": sv.WIDTH,
              "height": sv.HEIGHT, "length": "5", "quality": "turbo", "style": "animated", "seed": seed,
              "sounds": "Silence.", "first": [{"path": str(still)}], "last": [{"path": str(still)}]}
    folder, record = _run(job, model, inputs, name, f"Filming {what}")
    try:
        clip = next(o["name"] for o in record.get("outputs") or [] if o["name"].endswith(".mp4"))
        return sv.read_frames(folder / clip), grid
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class Models:
    """The models this job holds: asks for a picture model or a video model, letting go of the other first."""

    def __init__(self, job, config):
        self.job, self.held = job, None
        self.prefer = [m for m in [(config.get("options") or {}).get("video_model")] if m]

    def _ask(self, request, what):
        self.job.report(f"Waiting for {what}")
        model = self.job.need("picture_model", {**request, "release": [self.held] if self.held else []})
        if model.get("error"):
            raise RuntimeError(model["error"])
        self.held = model["model_id"]
        return model

    def pictures(self):
        return self._ask({"model": "auto", "needs": ["pixel_art"]}, "a picture model")

    def video(self):
        return self._ask({"model": "auto", "needs": ["video_loop"], "prefer": self.prefer}, "a video model")


# ----- shared steps -------------------------------------------------------------------------------------------------------

def palette_of(inputs):
    choice = inputs.get("palette") or "own"
    if choice == "file":
        files = inputs.get("palette_file") or []
        if not files:
            raise ValueError("Add a palette file, or choose another palette.")
        return choice, read_palette(files[0]["path"])
    if choice in PALETTES:
        return choice, PALETTES[choice]()
    if choice == "own":
        return choice, None
    raise ValueError("Choose a palette from the form.")


def seed_of(inputs):
    return inputs.get("seed") if isinstance(inputs.get("seed"), int) else random.randrange(1, 2**31)


def video_walks(job, models, views, description, colours, count, seed, turned="right"):
    """Each of the five standing views (front, three-quarter front, side, three-quarter back, back; the turned ones facing
    `turned`) filmed walking: ([[standing, walk frames...] per view], {direction word: warnings})."""
    model = models.video()
    near = "E" if turned == "right" else "W"
    directions = ("S", "S" + near, near, "N" + near, "N")
    walked, checks = [], {}
    for index, (direction, standing) in enumerate(zip(directions, views)):
        what = f"the {WORDS[direction]} walk ({index + 1} of 5)"
        clip, grid = film(job, model, standing, walk_prompt(description, direction), seed, f"walk-{direction}", what)
        job.report(f"Reading {what}")
        try:
            frames, heads = sv.walk_frames(clip, grid, colours, count, sv.outline_of(standing))
        except ValueError as exc:
            raise SpriteError(f"The {WORDS[direction]} walk: {exc}") from exc
        walked.append([standing, *frames])
        checks[WORDS[direction]] = sv.check_walk(frames, standing, heads)
    return walked, checks


def walking_steps(count):
    return ("standing", *(f"walk {n + 1}" for n in range(count)))


def check_text(checks):
    """The walk checks as one line: the directions with something to look at, or that all look right."""
    problems = [f"{word}: {', '.join(found)}" for word, found in checks.items() if found]
    return "; ".join(problems) if problems else "every walk loops and moves"


def finish(job, result, seed, started, extra, prompt=None):
    """Write the sheet (with its details), its Aseprite JSON, a walking preview when it walks, and a thumbnail."""
    cell_w, cell_h = result["cell"]
    steps = list(result["steps"])
    scale = max(1, 192 // cell_h)
    sheet_name = f"sprites-{seed}-{cell_w}x{cell_h}.png"
    info = sheet_info(result, seed=seed, **({"prompt": prompt} if prompt else {}))
    if len(steps) > 1:
        moving = [i for i, step in enumerate(steps) if step.startswith("walk")] or list(range(len(steps)))
        duration = 125 if steps[-1].startswith("walk") else 180
        shots = []
        for step in moving:
            shot = Image.new("RGBA", (cell_w * len(result["order"]), cell_h), (0, 0, 0, 0))
            for index, direction in enumerate(result["order"]):
                shot.paste(result["frames"][direction][step], (index * cell_w, 0))
            shots.append(shot.resize((shot.width * scale, shot.height * scale), Image.NEAREST))
        shots[0].save(job.output(f"walking-{seed}.gif", "image/gif"), save_all=True, append_images=shots[1:],
                      duration=duration, loop=0, disposal=2)
    else:
        duration = 150
    save_sheet(result["sheet"], job.output(sheet_name, "image/png"), info)
    with open(job.output(sheet_name[:-4] + ".json", "application/json"), "w", encoding="utf-8") as handle:
        json.dump(aseprite_json(info, sheet_name, result["sheet"].size, duration), handle, indent=1)
    job.detail(seed=seed, height=result["height"], cell=f"{cell_w}x{cell_h}",
               order=" ".join(WORDS[d] for d in result["order"]), frames=", ".join(steps), **extra)
    standing = Image.new("RGBA", (cell_w * 8, cell_h), (255, 255, 255, 255))
    for index, direction in enumerate(result["order"]):
        standing.alpha_composite(result["frames"][direction][0], (index * cell_w, 0))
    job.thumbnail(standing.resize((standing.width * scale, standing.height * scale), Image.NEAREST).convert("RGB"), size=1024)
    shutil.rmtree(job.dir / "work", ignore_errors=True)
    job.report(f"Done in {time.perf_counter() - started:.0f} s")


# ----- the modes ----------------------------------------------------------------------------------------------------------

def describe(config, inputs, job, started):
    description = str(inputs.get("prompt") or "").strip()
    body, motion = inputs.get("body") or "realistic", inputs.get("motion") or "walk"
    layout, turned = inputs.get("layout") or "row", inputs.get("turned") or "right"
    height = int(inputs.get("height") or 48)
    if not description or body not in BODY or motion not in MOTIONS or layout not in LAYOUTS or not 16 <= height <= 120:
        raise ValueError("Give a description, a height of 16 to 120 pixels, and the other choices from the form.")
    choice, palette = palette_of(inputs)
    seed, colors = seed_of(inputs), int(inputs.get("colors") or 32)
    count = int(inputs.get("walk_frames") or 8)
    models = Models(job, config)
    model = models.pictures()
    grid, width, picture_height = picture_size(height)
    common = {"size": f"{width}x{picture_height}", "pixel_art": grid, "colors": colors, "seed": seed}
    prompt = turnaround_prompt(description, body, "stand")
    pictures = {"stand": draw(job, model, {"prompt": prompt, **common}, "standing", "the five views")}
    extra = {"picture_model": model["name"], "palette": choice, "pixel_art": grid, "prompt_sent": prompt}
    try:
        if motion == "walk":
            stride = draw(job, model, {"prompt": turnaround_prompt(description, body, "walk"), **common}, "walking",
                          "the five views walking")
            pictures["walk"] = stride
            job.report("Making the eight directions")
            from sprite_sheet import build
            result = build(pictures["stand"], turned, layout, stride=stride, height=height, palette=palette)
        else:
            standing = _views(pictures["stand"], "standing")
            views, steps = [[f] for f in standing], ("standing",)
            if motion == "video":
                views, checks = video_walks(job, models, standing, description, sv.colours_of(*standing), count, seed,
                                            turned)
                steps = walking_steps(count)
                extra.update(video_model=models.held, checks=check_text(checks))
            job.report("Making the eight directions")
            result = assemble(views, turned, layout, height, palette, steps)
    except SpriteError:
        for pose, picture in pictures.items():  # kept, so the person can see what went wrong
            picture.save(job.output(f"turnaround-{pose}.png", "image/png"))
        raise
    finish(job, result, seed, started, extra, description)


def _load_sprite(path):
    """The figure in a person's sprite: an RGBA array cropped to it. A picture without transparency has its background (the
    commonest colour on its border) cleared; with several figures, the biggest is used."""
    picture = Image.open(path).convert("RGBA")
    rgba = np.asarray(picture)
    if (rgba[:, :, 3] == 255).all():
        rgba = clear_background(rgba[:, :, :3].copy())
    found = figures(rgba, minimum=0.05)
    if not found:
        raise SpriteError("No figure found in the sprite: it needs a plain or transparent background.")
    figure = max(found, key=lambda f: int((f[:, :, 3] > 0).sum()))
    if figure.shape[0] < 12:
        raise SpriteError("The sprite is too small to work from: at least 12 pixels tall.")
    if figure.shape[0] > 160:
        raise SpriteError("The sprite is too large: at most 160 pixels tall. Give it at its true pixel size, not enlarged.")
    return figure


def sprite(config, inputs, job, started):
    files = inputs.get("sprite") or []
    if not files:
        raise ValueError("Add your sprite.")
    description = str(inputs.get("prompt") or "").strip()
    faces, motion = inputs.get("faces") or "right", inputs.get("motion") or "video"
    layout = inputs.get("layout") or "row"
    if faces not in ("right", "left", "front") or motion not in ("video", "stand") or layout not in LAYOUTS:
        raise ValueError("Choose the sprite's direction, the frames and the order from the form.")
    figure = _load_sprite(files[0]["path"])
    if faces == "left":
        figure = figure[:, ::-1]  # worked on facing right; the left side is its mirror image anyway
    height = int(inputs["height"]) if inputs.get("height") else None  # by default, the sprite's own pixel size
    if height is not None and not 16 <= height <= 160:
        raise ValueError("The height is 16 to 160 pixels.")
    choice, palette = palette_of(inputs)
    seed, count = seed_of(inputs), int(inputs.get("walk_frames") or 8)
    colours = sv.colours_of(figure)
    models = Models(job, config)
    model = models.video()
    start = "front" if faces == "front" else "side"
    clip, grid = film(job, model, figure, turn_prompt(description, start), seed, "turn", "the sprite turning round")
    job.report("Reading the turn")
    turned_views, _ = sv.turn_views(clip, grid, colours, start, sv.outline_of(figure))
    turned_views["S" if start == "front" else "E"] = figure  # the sprite itself, exactly as given
    standing = [turned_views[d] for d in ("S", "SE", "E", "NE", "N")]
    views, steps = [[f] for f in standing], ("standing",)
    extra = {"video_model": model["name"], "palette": choice, "sprite_faces": faces}
    if motion == "video":
        views, checks = video_walks(job, models, standing, description, colours, count, seed)
        steps = walking_steps(count)
        extra["checks"] = check_text(checks)
    job.report("Making the eight directions")
    result = assemble(views, "right", layout, height, palette, steps)
    finish(job, result, seed, started, extra, description)


def redo(config, inputs, job, started):
    files = inputs.get("sheet") or []
    if not files:
        raise ValueError("Add the sheet to change.")
    direction, what = inputs.get("direction") or "E", inputs.get("redo") or "walk"
    if direction not in DIRECTIONS or what not in ("walk", "view"):
        raise ValueError("Choose a direction and what to redo from the form.")
    _, info, frames = read_sheet(files[0]["path"])
    steps, order = list(info["steps"]), list(info["order"])
    walking = len(steps) > 1
    if what == "walk" and not walking:
        raise SpriteError("That sheet has no walk to redo: it is standing only. Choose 'The view' to draw the direction "
                          "again.")
    description = str(inputs.get("prompt") or info.get("prompt") or "").strip()
    seed = seed_of(inputs)
    colours = sv.colours_of(*[f for d in order for f in frames[d]])
    models = Models(job, config)
    model = models.video()
    standing = frames[direction][0]
    if what == "view":
        start, source = ("front", frames["S"][0]) if direction in ("E", "W") else ("side", frames["E"][0])
        clip, grid = film(job, model, source, turn_prompt(description, start), seed, "turn",
                          f"the {WORDS[direction]} view again")
        job.report("Reading the turn")
        views, _ = sv.turn_views(clip, grid, colours, start, sv.outline_of(source))
        standing = views[direction]
    new = [standing]
    extra = {"video_model": model["name"], "redone": f"{WORDS[direction]} ({'view and walk' if what == 'view' else 'walk'})"}
    if walking:
        clip, grid = film(job, model, standing, walk_prompt(description, direction), seed, f"walk-{direction}",
                          f"the {WORDS[direction]} walk")
        job.report("Reading the walk")
        walk, heads = sv.walk_frames(clip, grid, colours, len(steps) - 1, sv.outline_of(standing))
        new += walk
        extra["checks"] = check_text({WORDS[direction]: sv.check_walk(walk, standing, heads)})
    frames[direction] = new
    if (inputs.get("mirror") or "yes") == "yes" and direction in TWIN:
        frames[TWIN[direction]] = [f[:, ::-1] for f in new]
        extra["redone"] += f", and {WORDS[TWIN[direction]]} to match"
    sheet, cell, images = lay_out(frames, order, steps)
    result = {"frames": images, "sheet": sheet, "cell": cell, "order": tuple(order), "steps": tuple(steps),
              "height": max(frames[d][0].shape[0] for d in order)}
    finish(job, result, seed, started, extra, description or None)


def recolour_sheet(config, inputs, job, started):
    files = inputs.get("sheet") or []
    if not files:
        raise ValueError("Add the sheet to recolour.")
    path = files[0]["path"]
    like = None
    if inputs.get("like"):
        text = str(inputs["like"]).strip().lstrip("#")
        try:
            like = tuple(bytes.fromhex(text)) if len(text) == 6 else None
        except ValueError:
            like = None
        if like is None:
            raise ValueError("Give the colour to change as six hex digits, such as #a03020.")
    settings = {"hue": float(inputs.get("hue") or 0), "saturation": float(inputs.get("saturation") or 100) / 100,
                "lightness": float(inputs.get("lightness") or 0) / 100, "like": like,
                "within": float(inputs.get("within") or 30), "keep_outlines": (inputs.get("keep_outlines") or "yes") == "yes"}
    seed = seed_of(inputs)
    try:
        _, info, frames = read_sheet(path)
    except SpriteError:
        info = None
    if info is None:  # any sprite or sheet: recoloured as it is, without the extras that need its details
        picture = np.asarray(Image.open(path).convert("RGBA"))
        out = Image.fromarray(recolour(picture, **settings))
        out.save(job.output(f"recoloured-{seed}.png", "image/png"))
        job.detail(seed=seed, **{k: v for k, v in settings.items() if v is not None})
        job.thumbnail(out.convert("RGB"), size=1024)
        job.report(f"Done in {time.perf_counter() - started:.0f} s")
        return
    frames = {d: [recolour(f, **settings) for f in frames[d]] for d in info["order"]}
    order, steps = tuple(info["order"]), tuple(info["steps"])
    sheet, cell, images = lay_out(frames, order, steps)
    result = {"frames": images, "sheet": sheet, "cell": cell, "order": order, "steps": steps, "height": info["height"]}
    extra = {"recolour": ", ".join(f"{k} {v}" for k, v in (("hue", f"{settings['hue']:+.0f}°"),
                                                           ("saturation", f"{settings['saturation'] * 100:.0f}%"),
                                                           ("lightness", f"{settings['lightness'] * 100:+.0f}"),
                                                           ("only", inputs.get("like") or None)) if v)}
    finish(job, result, seed, started, extra, info.get("prompt"))


MODES = {"describe": describe, "sprite": sprite, "redo": redo, "recolour": recolour_sheet}


def generate(config, inputs, job):
    started = time.perf_counter()
    mode = inputs.get("mode") or "describe"
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}.")
    MODES[mode](config, inputs, job, started)


if __name__ == "__main__":
    serve(lambda config, log=print: config, generate)
