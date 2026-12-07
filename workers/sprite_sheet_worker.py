"""Sprite sheet workflow: a character description in; pixel art in eight directions, standing or walking, out.

It draws nothing itself. A job asks the host for a picture model that draws pixel art (job.need("picture_model"), answered by
PictureModelBroker, which starts Krea 2 if it is not running and stops it afterwards if it started it). The model draws a
five-view turnaround in one row and, for a walk, the same turnaround mid-stride with the same seed (Krea keeps the character
alike across the two). sprite_sheet.py makes the frames from the true-size pictures: the background cleared, the three turned
views mirrored for the other side, every frame on a cell of one size, in the colours of a palette when one is chosen.

The picture is sized so the figures come out about as tall as asked: the pixel-art LoRAs draw a pixel of a fixed size (8, 16
or 32 picture pixels), and the figures fill the picture's height but for about two pixels. A small resize makes it exact.

Runs in an environment with numpy and Pillow (the picture worker's). It uses no graphics card.

Inputs: prompt (the character, required), body ("realistic" | "stylised"), height (16-120 pixels), motion ("walk" | "stand"),
    layout ("row" | "ags"), palette ("own" | "ega" | "vga" | "file", with palette_file [{"path"}]), turned ("right" | "left":
    which way the model drew the turned views), colors (2-256, default 32), seed.
"""
import json
import random
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

from gs_worker import JobCancelled, serve
from PIL import Image
from sprite_sheet import LAYOUTS, PALETTES, TURNAROUND, WORDS, SpriteError, build, read_palette

BODY = {
    "realistic": "Realistic adult human proportions, about 7.5 heads tall, small head, long arms and legs. Not chibi, not cartoon, "
                 "not big-headed.",
    "stylised": "Stylised game-character proportions, a slightly large head.",
}
POSE = {
    "stand": "standing",
    "walk": "walking mid-stride with one leg far forward and the other far back, arms swinging",
}
BLOCK = {"128": 8, "64": 16, "32": 32}  # picture pixels per sprite pixel for each pixel-art LoRA
MARGIN = 4  # sprite pixels of picture above the figures' height: they fill all but about two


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


def _call(method, url, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def draw(job, model, inputs, name, what):
    """Have the picture model draw one turnaround; its true-size picture (PIL), with the model's own folder removed."""
    base = f"http://127.0.0.1:{model['port']}"
    picture_job = f"{job.job_id[:40]}-{name}"
    status, body = _call("POST", f"{base}/generate", {"job_id": picture_job, "inputs": inputs})
    if status != 202:
        raise RuntimeError(f"{model['name']} did not take the picture: {(body or {}).get('error') or status}")
    folder = Path(model["output_dir"]) / picture_job
    try:
        while True:
            if job.cancel_requested:
                _call("POST", f"{base}/jobs/{picture_job}/cancel", {})
                raise JobCancelled()
            status, record = _call("GET", f"{base}/jobs/{picture_job}")
            if status != 200:
                raise RuntimeError(f"{model['name']} lost the picture (HTTP {status}).")
            if record["status"] == "done":
                break
            if record["status"] in ("failed", "cancelled"):
                raise RuntimeError(f"{model['name']}: {record.get('error') or record['status']}")
            if record.get("progress"):
                job.report(f"Drawing {what}: {record['progress']}")
            time.sleep(1)
        names = [output["name"] for output in record.get("outputs") or []]
        small = next(n for n in names if n.startswith("pixel-art-") and n.rsplit("-", 1)[-1][:-4].count("x") == 1)
        picture = Image.open(folder / small)
        picture.load()
        return picture
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # the picture model's own copy; this job keeps what it needs


def walk_preview(result, scale):
    """An animated GIF of every direction walking, side by side in the sheet's order, enlarged `scale` times."""
    width, height = result["cell"]
    shots = []
    for step in range(len(result["steps"])):
        shot = Image.new("RGBA", (width * len(result["order"]), height), (0, 0, 0, 0))
        for index, direction in enumerate(result["order"]):
            shot.paste(result["frames"][direction][step], (index * width, 0))
        shots.append(shot.resize((shot.width * scale, shot.height * scale), Image.NEAREST))
    return shots


def generate(_, inputs, job):
    started = time.perf_counter()
    description = str(inputs.get("prompt") or "").strip()
    body, motion = inputs.get("body") or "realistic", inputs.get("motion") or "walk"
    layout, turned = inputs.get("layout") or "row", inputs.get("turned") or "right"
    height = int(inputs.get("height") or 48)
    choice = inputs.get("palette") or "own"
    if not description or body not in BODY or motion not in POSE or layout not in LAYOUTS or not 16 <= height <= 120:
        raise ValueError("Give a description, a height of 16 to 120 pixels, and the other choices from the form.")
    if choice == "file":
        files = inputs.get("palette_file") or []
        if not files:
            raise ValueError("Add a palette file, or choose another palette.")
        palette = read_palette(files[0]["path"])
    elif choice in PALETTES:
        palette = PALETTES[choice]()
    elif choice == "own":
        palette = None
    else:
        raise ValueError("Choose a palette from the form.")
    seed = inputs.get("seed") if isinstance(inputs.get("seed"), int) else random.randrange(1, 2**31)
    colors = int(inputs.get("colors") or 32)

    job.report("Waiting for a picture model")
    model = job.need("picture_model", {"model": "auto", "needs": ["pixel_art"]})
    if model.get("error"):
        raise RuntimeError(model["error"])
    grid, width, picture_height = picture_size(height)
    common = {"size": f"{width}x{picture_height}", "pixel_art": grid, "colors": colors, "seed": seed}
    prompts = {"stand": turnaround_prompt(description, body, "stand")}
    pictures = {"stand": draw(job, model, {"prompt": prompts["stand"], **common}, "standing", "the five views")}
    if motion == "walk":
        prompts["walk"] = turnaround_prompt(description, body, "walk")
        pictures["walk"] = draw(job, model, {"prompt": prompts["walk"], **common}, "walking", "the five views walking")
    job.report("Making the eight directions")
    try:
        result = build(pictures["stand"], turned, layout, stride=pictures.get("walk"), height=height, palette=palette)
    except SpriteError:
        for pose, picture in pictures.items():  # kept, so the person can see what went wrong
            picture.save(job.output(f"turnaround-{pose}.png", "image/png"))
        raise

    cell_w, cell_h = result["cell"]
    scale = max(1, 192 // cell_h)
    sheet_name = f"sprites-{seed}-{cell_w}x{cell_h}.png"
    if motion == "walk":
        shots = walk_preview(result, scale)
        shots[0].save(job.output(f"walking-{seed}.gif", "image/gif"), save_all=True, append_images=shots[1:], duration=180,
                      loop=0, disposal=2)
    result["sheet"].save(job.output(sheet_name, "image/png"))
    job.detail(seed=seed, picture_model=model["name"], height=result["height"], cell=f"{cell_w}x{cell_h}",
               order=" ".join(WORDS[d] for d in result["order"]), frames=", ".join(result["steps"]),
               palette=choice, pixel_art=grid, prompt_sent=prompts["stand"])
    standing = Image.new("RGBA", (cell_w * 8, cell_h), (255, 255, 255, 255))
    for index, direction in enumerate(result["order"]):
        standing.alpha_composite(result["frames"][direction][0], (index * cell_w, 0))
    job.thumbnail(standing.resize((standing.width * scale, standing.height * scale), Image.NEAREST).convert("RGB"), size=1024)
    job.report(f"Done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    serve(lambda config, log=print: config, generate)
