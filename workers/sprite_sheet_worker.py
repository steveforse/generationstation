"""Sprite sheet workflow: a character description in; eight walking directions as pixel art on a transparent sheet out.

It draws nothing itself. A job asks the host for a picture model that draws pixel art (job.need("picture_model"), answered by
PictureModelBroker, which starts Krea 2 if it is not running and stops it afterwards if it started it), has it draw a five-view
turnaround in one row, then makes the eight directions from the true-size picture (sprite_sheet.py): the background cleared, the
three turned views mirrored for the other side, every figure on a cell of one size, laid out in the order asked for.

Runs in an environment with numpy and Pillow (the picture worker's). It uses no graphics card.

Inputs: prompt (the character, required), body ("realistic" | "stylised"), size ("large" | "medium"), layout ("row" | "ags"),
    turned ("right" | "left": which way the model drew the turned views), colors (2-256, default 32), seed.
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
from sprite_sheet import LAYOUTS, TURNAROUND, WORDS, SpriteError, build

# The pixel-art LoRA for each size, on a wide 1344x768 picture: 128 gives figures about 90 pixels tall, 64 about 45.
GRID = {"large": "128", "medium": "64"}
BODY = {
    "realistic": "Realistic adult human proportions, about 7.5 heads tall, small head, long arms and legs. Not chibi, not cartoon, "
                 "not big-headed.",
    "stylised": "Stylised game-character proportions, a slightly large head.",
}


def turnaround_prompt(description, body):
    return ("low resolution 8-bit pixel art character turnaround sheet, white background\n\n"
            f"{description.strip()} {BODY[body]}\n\n"
            "Five full body views of the same character in one row, left to right, evenly spaced with space between them, same "
            "height, standing: " + ", ".join(f"{view} view" for view in TURNAROUND[:2]) + ", side profile view, "
            + ", ".join(f"{view} view" for view in TURNAROUND[3:]) + ". The turned views face to the right.")


def _call(method, url, payload=None, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def draw(job, model, inputs):
    """Have the picture model draw the turnaround; the folder it wrote, and its job record."""
    base = f"http://127.0.0.1:{model['port']}"
    picture_job = f"{job.job_id[:40]}-turnaround"
    status, body = _call("POST", f"{base}/generate", {"job_id": picture_job, "inputs": inputs})
    if status != 202:
        raise RuntimeError(f"{model['name']} did not take the picture: {(body or {}).get('error') or status}")
    while True:
        if job.cancel_requested:
            _call("POST", f"{base}/jobs/{picture_job}/cancel", {})
            raise JobCancelled()
        status, record = _call("GET", f"{base}/jobs/{picture_job}")
        if status != 200:
            raise RuntimeError(f"{model['name']} lost the picture (HTTP {status}).")
        if record["status"] == "done":
            return Path(model["output_dir"]) / picture_job, record
        if record["status"] in ("failed", "cancelled"):
            raise RuntimeError(f"{model['name']}: {record.get('error') or record['status']}")
        if record.get("progress"):
            job.report(f"Drawing the five views: {record['progress']}")
        time.sleep(1)


def generate(_, inputs, job):
    started = time.perf_counter()
    description = str(inputs.get("prompt") or "").strip()
    body, size = inputs.get("body") or "realistic", inputs.get("size") or "large"
    layout, turned = inputs.get("layout") or "row", inputs.get("turned") or "right"
    if not description or body not in BODY or size not in GRID or layout not in LAYOUTS:
        raise ValueError("Give a description, and a body, size and layout from the form.")
    seed = inputs.get("seed") if isinstance(inputs.get("seed"), int) else random.randrange(1, 2**31)
    colors = int(inputs.get("colors") or 32)

    job.report("Waiting for a picture model")
    model = job.need("picture_model", {"model": "auto", "needs": ["pixel_art"]})
    if model.get("error"):
        raise RuntimeError(model["error"])
    prompt = turnaround_prompt(description, body)
    folder, record = draw(job, model, {"prompt": prompt, "size": "wide", "pixel_art": GRID[size], "colors": colors, "seed": seed})
    try:
        names = [output["name"] for output in record.get("outputs") or []]
        small = next(name for name in names if name.startswith("pixel-art-") and name.rsplit("-", 1)[-1][:-4].count("x") == 1)
        large = next(name for name in names if name.startswith("pixel-art-") and name != small)
        turnaround = Image.open(folder / small)
        drawn = Image.open(folder / large)
        drawn.load()
        job.report("Making the eight directions")
        try:
            result = build(turnaround, turned, layout)
        except SpriteError:
            drawn.save(job.output("turnaround.png", "image/png"))  # kept, so the person can see what went wrong
            raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)  # the picture model's own copy; this job keeps what it needs

    sheet = result["sheet"]
    scale = max(1, 384 // sheet.height)
    preview = sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)
    preview.save(job.output(f"sprites-{seed}-preview.png", "image/png"))
    sheet.save(job.output(f"sprites-{seed}.png", "image/png"))
    for index, direction in enumerate(result["order"]):
        result["frames"][direction].save(job.output(f"{index}-{WORDS[direction]}.png", "image/png"))
    drawn.save(job.output("turnaround.png", "image/png"))
    job.detail(seed=seed, picture_model=model["name"], turned=turned,
               cell=f"{result['cell'][0]}x{result['cell'][1]}", order=" ".join(WORDS[d] for d in result["order"]), prompt_sent=prompt)
    thumb = Image.new("RGBA", preview.size, (255, 255, 255, 255))
    thumb.alpha_composite(preview)
    job.thumbnail(thumb.convert("RGB"), size=1024)
    job.report(f"Done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    serve(lambda config, log=print: config, generate)
