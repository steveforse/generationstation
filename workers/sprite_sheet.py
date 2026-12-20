"""Eight walking directions from a five-view turnaround (front, three-quarter front, side, three-quarter back, back), drawn as
clean pixel art at true size on a plain background, and from a second turnaround of the same character mid-stride, a walk.

1. The background (the most common colour on the border) is made transparent: everywhere it joins the edge, and the closed
   gaps of it inside a figure (between an arm and the body, between the legs), down to single pixels: in the sheets tried, a
   lone background pixel inside a figure was a gap, not a highlight.
2. The figures are the runs of columns that hold something, left to right; a run much smaller than the biggest is a speck.
   Figures that touch (a hand on the next one's arm, at the smaller size) are split at the thinnest column of the widest run.
3. Which way the turned views face is given: Krea 2 drew them facing right in every turnaround tried, and the prompt asks for
   that. Reading it from the silhouette was tried and dropped: the feet lean either way, and at 45 pixels tall the head's lean is
   a fraction of a pixel.
4. With a height asked for, every figure is scaled by one factor (nearest neighbour) so the tallest standing view is exactly
   that tall. The picture model was asked for a picture that draws them within a pixel or two of it, so this moves little.
5. A walk is four frames per direction: standing, mid-stride, standing, the other stride. Facing the viewer or away, the other
   stride is the stride mirrored; from the side it is the same stride again (a side view mirrored would face the other way).
6. The three turned views are mirrored for the other side, every frame is put on a cell of one size (feet on the bottom row, the
   head centred, so a stride's legs do not shift the body) and the colours are moved to a palette when one is given.
7. The sheet has a row per direction in the order asked for, a frame per column; standing only, it is one row.
"""
import json
import re
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image
from pixel_art import to_oklab

DIRECTIONS = ("S", "SE", "E", "NE", "N", "NW", "W", "SW")
WORDS = {"S": "down", "SE": "down-right", "E": "right", "NE": "up-right", "N": "up", "NW": "up-left", "W": "left", "SW": "down-left"}
LAYOUTS = {
    "row": DIRECTIONS,
    # Adventure Game Studio's view loops: 0 down, 1 left, 2 right, 3 up, then the diagonals.
    "ags": ("S", "W", "E", "N", "SE", "NE", "SW", "NW"),
}
TURNAROUND = ("front", "three-quarter front", "side", "three-quarter back", "back")


class SpriteError(ValueError):
    pass


def background(pixels):
    """The colour most common on the picture's border."""
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    colours, counts = np.unique(border.reshape(-1, 3), axis=0, return_counts=True)
    return colours[counts.argmax()]


def _regions(mask):
    """The 4-connected regions of a boolean picture, as lists of (y, x)."""
    h, w = mask.shape
    seen = np.zeros_like(mask)
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        region, queue = [], deque([(y0, x0)])
        seen[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            region.append((y, x))
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        yield region


def clear_background(pixels, tolerance=24, keep_up_to=0):
    """An RGBA picture with the background made transparent: each region of it that joins the border, and each closed one
    of more than `keep_up_to` pixels (a gap between limbs; a smaller one is an eye or a glint and stays)."""
    h, w = pixels.shape[:2]
    near = np.abs(pixels.astype(int) - background(pixels).astype(int)).max(2) <= tolerance
    clear = np.zeros((h, w), bool)
    for region in _regions(near):
        ys, xs = zip(*region)
        if len(region) > keep_up_to or min(ys) == 0 or min(xs) == 0 or max(ys) == h - 1 or max(xs) == w - 1:
            clear[ys, xs] = True
    return np.dstack([pixels, np.where(clear, 0, 255).astype(np.uint8)])


def _split(runs, opaque, count):
    """Split the widest runs at their thinnest column (away from their outer quarters) until there are `count`, as long as the
    widest is at least half as wide again as the others (two figures joined); one figure on its own is never cut up."""
    runs = list(runs)
    while len(runs) < count:
        a, b = max(runs, key=lambda run: run[1] - run[0])
        others = [y - x for x, y in runs if (x, y) != (a, b)]
        if not others or b - a < 1.5 * float(np.median(others)):
            break
        lo, hi = a + (b - a) // 4, b - (b - a) // 4
        if hi - lo < 2:
            break
        thickness = opaque[:, lo:hi].sum(0)
        cut = lo + int(thickness.argmin())
        index = runs.index((a, b))
        runs[index:index + 1] = [(a, cut), (cut + 1, b)] if thickness.min() else [(a, cut), (cut, b)]
    return runs


def figures(rgba, minimum=0.15, count=None):
    """The figures left to right, each cropped to what it holds (an RGBA array). Runs of columns with anything opaque, apart
    from runs with under `minimum` of the biggest run's opaque pixels (specks); with `count`, touching figures are split until
    there are that many. A column cut through drops its pixels (a one-pixel touch)."""
    opaque = rgba[:, :, 3] > 0
    used = opaque.any(0)
    runs, start = [], None
    for x, on in enumerate([*used, False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            runs.append((start, x))
            start = None
    sizes = [opaque[:, a:b].sum() for a, b in runs]
    keep = [(a, b) for (a, b), size in zip(runs, sizes) if size >= minimum * max(sizes, default=0)]
    if count is not None and 0 < len(keep) < count:
        keep = _split(keep, opaque, count)
    found = []
    for a, b in keep:
        rows = np.flatnonzero(opaque[:, a:b].any(1))
        if not len(rows):
            continue
        found.append(rgba[rows[0]:rows[-1] + 1, a:b])
    return found


def head_column(figure):
    """The column of the middle of the head: the mean column of the opaque pixels in the figure's top eighth."""
    opaque = figure[:, :, 3] > 0
    top = opaque[:max(2, figure.shape[0] // 8)]
    columns = np.nonzero(top)[1] if top.any() else np.nonzero(opaque)[1]
    return float(columns.mean()) if len(columns) else figure.shape[1] / 2


def scale(figure, factor):
    """A figure resized by `factor` with nearest neighbour (pixel art keeps its pixels' colours)."""
    if factor == 1:
        return figure
    h, w = figure.shape[:2]
    rows = np.minimum((np.arange(max(1, round(h * factor))) + 0.5) / factor, h - 1).astype(int)
    cols = np.minimum((np.arange(max(1, round(w * factor))) + 0.5) / factor, w - 1).astype(int)
    return figure[rows][:, cols]


def _cell(figure, width, height):
    """The figure on a transparent cell, feet on the bottom row and the middle of its head on the middle column."""
    cell = np.zeros((height, width, 4), np.uint8)
    h, w = figure.shape[:2]
    x = width // 2 - round(head_column(figure))
    cell[height - h:, x:x + w] = figure
    return cell


def _views(picture, what):
    found = figures(clear_background(np.asarray(picture.convert("RGB"))), count=5)
    if len(found) != 5:
        raise SpriteError(f"The model drew {len(found)} figures {what} where five views were asked for (or some touch). "
                          "Try another seed.")
    return found


# ----- palettes ----------------------------------------------------------------------------------------------------------

def _eight(v):
    """A VGA DAC level (0-63) as 0-255."""
    return (v << 2) | (v >> 4)


def _sixteen(lo, melo, mehi, hi):
    colours = []
    for i in range(16):
        h, l = (hi, melo) if i & 8 else (mehi, lo)
        r, g, b = (h if i & 4 else l), (h if i & 2 else l), (h if i & 1 else l)
        colours.append((r, melo if i == 6 else g, b))  # 6 is brown, not dark yellow
    return colours


def _cycle(lo, melo, me, mehi, hi):
    """24 hues, blue to magenta, red, yellow, green, cyan and back toward blue (the VGA BIOS's order)."""
    colours, hue = [], 1  # bits: 4 red, 2 green, 1 blue
    for channel in (4, 1, 2, 4, 1, 2):
        up = not hue & channel
        steps = (melo, me, mehi) if up else (mehi, me, melo)
        base = [hi if hue & bit else lo for bit in (4, 2, 1)]
        colours.append(tuple(base))
        for value in steps:
            colour = list(base)
            colour[(4, 2, 1).index(channel)] = value
            colours.append(tuple(colour))
        hue ^= channel
    return colours


def vga_palette():
    """The VGA's default 256 colours (mode 13h): the 16 EGA colours, 16 greys, nine 24-hue cycles, eight blacks."""
    levels = _sixteen(0, 21, 42, 63) + [(v, v, v) for v in (0, 5, 8, 11, 14, 17, 20, 24, 28, 32, 36, 40, 45, 50, 56, 63)]
    for cycle in ((0, 16, 31, 47, 63), (31, 39, 47, 55, 63), (45, 49, 54, 58, 63), (0, 7, 14, 21, 28), (14, 17, 21, 24, 28),
                  (20, 22, 24, 26, 28), (0, 4, 8, 12, 16), (8, 10, 12, 14, 16), (11, 12, 13, 15, 16)):
        levels += _cycle(*cycle)
    levels += [(0, 0, 0)] * 8
    return np.array([[_eight(v) for v in colour] for colour in levels], np.uint8)


PALETTES = {"ega": lambda: vga_palette()[:16], "vga": vga_palette}


def read_palette(path):
    """The colours of a palette file: GIMP (.gpl), JASC or RIFF (.pal), Lospec (.hex), or a picture of swatches (its colours,
    in the order they first appear). An (n, 3) uint8 array of 2 to 256 distinct colours."""
    path = Path(path)
    data = path.read_bytes()
    suffix = path.suffix.lower()
    colours = []
    if data[:4] == b"RIFF" and data[8:12] == b"PAL ":
        at = data.find(b"data", 12)
        if at < 0:
            raise SpriteError("That .pal file has no colours in it.")
        count = int.from_bytes(data[at + 10:at + 12], "little")
        colours = [tuple(data[at + 12 + 4 * i:at + 15 + 4 * i]) for i in range(count)]
    elif suffix in (".gpl", ".pal", ".hex", ".txt"):
        lines = data.decode("utf-8-sig", "replace").splitlines()
        jasc = lines[:1] == ["JASC-PAL"]
        for number, line in enumerate(lines):
            line = line.strip()
            hexed = re.fullmatch(r"#?([0-9A-Fa-f]{6})(?:[0-9A-Fa-f]{2})?", line)
            if hexed:
                colours.append(tuple(bytes.fromhex(hexed[1])))
                continue
            if not line or line.startswith(("#", ";", "GIMP", "Name:", "Columns:")) or (jasc and number < 3):
                continue
            numbers = re.match(r"(\d+)\s+(\d+)\s+(\d+)", line)
            if not numbers or max(int(n) for n in numbers.groups()) > 255:
                raise SpriteError(f"Could not read line {number + 1} of the palette: {line[:40]!r}.")
            colours.append(tuple(int(n) for n in numbers.groups()))
    else:
        try:
            picture = Image.open(path).convert("RGBA")
        except Exception as exc:
            raise SpriteError("The palette is not a palette file (.gpl, .pal, .hex) or a picture.") from exc
        pixels = np.asarray(picture).reshape(-1, 4)
        pixels = pixels[pixels[:, 3] > 0][:, :3]
        _, first = np.unique(pixels, axis=0, return_index=True)
        colours = [tuple(pixels[i]) for i in sorted(first)]
    unique = list(dict.fromkeys(colours))
    if not 2 <= len(unique) <= 256:
        raise SpriteError(f"A palette needs 2 to 256 colours; that one has {len(unique)}.")
    return np.array(unique, np.uint8)


def to_palette(rgba, palette):
    """An RGBA array whose opaque pixels take the nearest palette colour (in OKLab, so by how alike they look)."""
    out = rgba.copy()
    opaque = out[:, :, 3] > 0
    if not opaque.any():
        return out
    colours, inverse = np.unique(out[opaque][:, :3], axis=0, return_inverse=True)
    lab, pal = to_oklab(colours), to_oklab(palette)
    nearest = ((lab[:, None, :] - pal[None, :, :]) ** 2).sum(2).argmin(1)
    out[opaque, :3] = palette[nearest][inverse.reshape(-1)]
    return out


# ----- the sheet ---------------------------------------------------------------------------------------------------------

def lay_out(frames, order, steps, mirrors=None):
    """A sheet from cropped figures: {direction: [RGBA array, ...]} with as many frames per direction as `steps`. Every frame
    goes on a cell of one size (feet on the bottom row, the head on the middle column); a row per direction when there are
    several frames, one row when there is one. `mirrors` maps a direction to the one whose cells it mirrors exactly (its own
    frames are then not needed). Returns (sheet image, cell (w, h), {direction: [cell image, ...]})."""
    mirrors = mirrors or {}
    drawn = [d for d in order if d not in mirrors]
    every = [f for direction in drawn for f in frames[direction]]
    # Odd, so a mirrored cell keeps its head on the same middle column.
    width = 2 * max(max(round(head_column(f)), f.shape[1] - round(head_column(f))) for f in every) + 1
    height = max(f.shape[0] for f in every)
    cells = {d: [_cell(f, width, height) for f in frames[d]] for d in drawn}
    for direction, source in mirrors.items():
        cells[direction] = [c[:, ::-1] for c in cells[source]]
    if len(steps) > 1:
        sheet = np.concatenate([np.concatenate(cells[d], axis=1) for d in order], axis=0)
    else:
        sheet = np.concatenate([cells[d][0] for d in order], axis=1)
    images = {d: [Image.fromarray(np.ascontiguousarray(c)) for c in cells[d]] for d in order}
    return Image.fromarray(np.ascontiguousarray(sheet)), (width, height), images


MIRRORS = {"right": {"SW": "SE", "W": "E", "NW": "NE"}, "left": {"SE": "SW", "E": "W", "NE": "NW"}}


def assemble(views, turned="right", layout="row", height=None, palette=None, steps=("standing",)):
    """Eight directions from the five views (front, three-quarter front, side, three-quarter back, back), each a list of
    cropped figures, one per step, the first standing. The turned views face `turned`; they are mirrored for the other
    side. With a height, every frame is scaled by the factor that makes the tallest standing view exactly that tall.
    Returns {"frames": {direction: [RGBA image, ...]}, "sheet", "cell", "order", "steps", "height"}."""
    if layout not in LAYOUTS:
        raise SpriteError(f"Layout must be one of {', '.join(LAYOUTS)}.")
    if turned not in ("right", "left"):
        raise SpriteError("The turned views face right or left.")
    tallest = max(view[0].shape[0] for view in views)
    factor = height / tallest if height else 1
    views = [[scale(f, factor) for f in view] for view in views]
    if palette is not None:
        views = [[to_palette(f, palette) for f in view] for view in views]
    front, three_front, side, three_back, back = views
    near = "E" if turned == "right" else "W"
    frames = {"S": front, "N": back, "S" + near: three_front, near: side, "N" + near: three_back}
    order = LAYOUTS[layout]
    sheet, cell, images = lay_out(frames, order, steps, MIRRORS[turned])
    return {"frames": images, "sheet": sheet, "cell": cell, "order": order, "steps": tuple(steps),
            "height": max(view[0].shape[0] for view in views)}


def build(turnaround, turned="right", layout="row", stride=None, height=None, palette=None):
    """From a true-size turnaround picture (PIL, five figures on a plain background) whose turned views face `turned`, and
    optionally the same turnaround mid-stride: the eight directions as assemble() gives them. A walk is four frames:
    standing, stride, standing, the other stride (the stride mirrored facing the viewer or away; the same stride turned)."""
    standing = _views(turnaround, "standing")
    if stride is None:
        return assemble([[f] for f in standing], turned, layout, height, palette)
    walking = _views(stride, "walking")
    views = [[s, w, s, w[:, ::-1] if index in (0, 4) else w] for index, (s, w) in enumerate(zip(standing, walking))]
    return assemble(views, turned, layout, height, palette, ("standing", "stride", "standing", "other stride"))


# ----- a sheet's details, read back ---------------------------------------------------------------------------------------

INFO_KEY = "generationstation-sprites"


def sheet_info(result, **extra):
    """What a later job needs to take the sheet apart again: its cell, direction order and frames, and what made it."""
    return {"version": 1, "cell": list(result["cell"]), "order": list(result["order"]), "steps": list(result["steps"]),
            "height": result["height"], **extra}


def save_sheet(image, path, info):
    """Save the sheet as PNG with its details in a text chunk (kept by image tools that keep PNG text, and by uploads)."""
    from PIL.PngImagePlugin import PngInfo
    chunk = PngInfo()
    chunk.add_text(INFO_KEY, json.dumps(info))
    image.save(path, pnginfo=chunk)


def read_sheet(path):
    """A sheet this workflow made: (RGBA image, its details, {direction: [cropped RGBA array, ...]})."""
    image = Image.open(path)
    raw = image.info.get(INFO_KEY) or (getattr(image, "text", None) or {}).get(INFO_KEY)
    if not raw:
        raise SpriteError("That picture is not a sheet made by this workflow (its details are missing). Use the sprites PNG "
                          "from a result as it was downloaded, not a screenshot or a re-saved copy.")
    info = json.loads(raw)
    image = image.convert("RGBA")
    width, height = info["cell"]
    pixels = np.asarray(image)
    rows = len(info["order"]) if len(info["steps"]) > 1 else 1
    if pixels.shape[0] != rows * height or pixels.shape[1] != width * (len(info["steps"]) if rows > 1 else len(info["order"])):
        raise SpriteError("The sheet's size does not match its details: was it cropped or resized?")
    frames = {}
    for index, direction in enumerate(info["order"]):
        cells = ([pixels[index * height:(index + 1) * height, step * width:(step + 1) * width]
                  for step in range(len(info["steps"]))] if rows > 1 else
                 [pixels[:, index * width:(index + 1) * width]])
        frames[direction] = [crop(cell) for cell in cells]
    return image, info, frames


def crop(rgba):
    """The part of an RGBA array that holds anything, or a 1x1 clear pixel when nothing does."""
    opaque = rgba[:, :, 3] > 0
    if not opaque.any():
        return np.zeros((1, 1, 4), np.uint8)
    rows, cols = np.flatnonzero(opaque.any(1)), np.flatnonzero(opaque.any(0))
    return rgba[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def aseprite_json(info, image_name, size, duration=150):
    """The sheet's frames and one tag per direction in Aseprite's JSON layout (hash form), which Godot, Unity, Phaser and
    most sheet importers read. Frames are numbered row by row; a tag spans a direction's frames."""
    width, height = info["cell"]
    steps, order = info["steps"], info["order"]
    frames, tags, number = {}, [], 0
    for row, direction in enumerate(order):
        first = number
        for step in range(len(steps)):
            x, y = (step * width, row * height) if len(steps) > 1 else (row * width, 0)
            frames[f"{WORDS[direction]} {step}"] = {
                "frame": {"x": x, "y": y, "w": width, "h": height}, "rotated": False, "trimmed": False,
                "spriteSourceSize": {"x": 0, "y": 0, "w": width, "h": height}, "sourceSize": {"w": width, "h": height},
                "duration": duration}
            number += 1
        tags.append({"name": WORDS[direction], "from": first, "to": number - 1, "direction": "forward"})
    return {"frames": frames, "meta": {"app": "Generation Station sprite sheet", "version": "1", "image": image_name,
                                       "format": "RGBA8888", "size": {"w": size[0], "h": size[1]}, "scale": "1",
                                       "frameTags": tags}}


# ----- recolouring ---------------------------------------------------------------------------------------------------------

def recolour(rgba, hue=0.0, saturation=1.0, lightness=0.0, like=None, within=30.0, keep_outlines=True):
    """An RGBA array with its colours changed in OKLab (so lightness stays as it looks): the hue turned by `hue` degrees,
    the colourfulness multiplied by `saturation`, `lightness` added (-1 to 1). With `like` (an RGB colour), only colours
    within `within` degrees of its hue change (a red tabard, not the steel). Dark, nearly grey colours (outlines) stay
    unless `keep_outlines` is False."""
    from pixel_art import from_oklab
    out = rgba.copy()
    opaque = out[:, :, 3] > 0
    if not opaque.any():
        return out
    colours, inverse = np.unique(out[opaque][:, :3], axis=0, return_inverse=True)
    lab = to_oklab(colours)
    L, a, b = lab.T
    chroma, angle = np.hypot(a, b), np.degrees(np.arctan2(b, a))
    change = np.ones(len(colours), bool)
    if keep_outlines:
        change &= ~((L < 0.3) & (chroma < 0.05))
    if like is not None:
        target = to_oklab(np.array([like]))[0]
        target_angle = np.degrees(np.arctan2(target[2], target[1]))
        gap = np.abs((angle - target_angle + 180) % 360 - 180)
        change &= (gap <= within) & (chroma >= 0.03)
    new_angle = np.radians(angle + hue)
    new_chroma = chroma * saturation
    new = np.stack([np.clip(L + lightness, 0, 1), new_chroma * np.cos(new_angle), new_chroma * np.sin(new_angle)], axis=1)
    result = np.where(change[:, None], from_oklab(new), colours)
    out[opaque, :3] = result[inverse.reshape(-1)]
    return out
