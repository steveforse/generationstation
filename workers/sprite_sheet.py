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

def build(turnaround, turned="right", layout="row", stride=None, height=None, palette=None):
    """From a true-size turnaround picture (PIL, five figures on a plain background) whose turned views face `turned`, and
    optionally the same turnaround mid-stride: {"frames": {direction: [RGBA image, ...]}, "sheet": RGBA image,
    "cell": (w, h), "order": directions in sheet order, "steps": what each column is, "height": the standing height}."""
    if layout not in LAYOUTS:
        raise SpriteError(f"Layout must be one of {', '.join(LAYOUTS)}.")
    if turned not in ("right", "left"):
        raise SpriteError("The turned views face right or left.")
    standing = _views(turnaround, "standing")
    walking = _views(stride, "walking") if stride is not None else None
    tallest = max(f.shape[0] for f in standing)
    factor = height / tallest if height else 1
    standing = [scale(f, factor) for f in standing]
    walking = [scale(f, factor) for f in walking] if walking else None
    if palette is not None:
        standing = [to_palette(f, palette) for f in standing]
        walking = [to_palette(f, palette) for f in walking] if walking else None

    every = standing + (walking or [])
    # Odd, so a mirrored frame keeps its head on the same middle column.
    width = 2 * max(max(round(head_column(f)), f.shape[1] - round(head_column(f))) for f in every) + 1
    cell_height = max(f.shape[0] for f in every)
    stand = [_cell(f, width, cell_height) for f in standing]
    if walking:
        walk = [_cell(f, width, cell_height) for f in walking]
        # Facing the viewer or away, the other leg forward is the stride mirrored; turned, it is the same stride again.
        views = [[s, w, s, w[:, ::-1] if index in (0, 4) else w] for index, (s, w) in enumerate(zip(stand, walk))]
        steps = ("standing", "stride", "standing", "other stride")
    else:
        views = [[s] for s in stand]
        steps = ("standing",)
    front, three_front, side, three_back, back = views
    near, far = ("E", "W") if turned == "right" else ("W", "E")
    mirrored = lambda frames: [frame[:, ::-1] for frame in frames]
    frames = {"S": front, "N": back, "S" + near: three_front, near: side, "N" + near: three_back,
              "S" + far: mirrored(three_front), far: mirrored(side), "N" + far: mirrored(three_back)}
    order = LAYOUTS[layout]
    if walking:
        sheet = np.concatenate([np.concatenate(frames[d], axis=1) for d in order], axis=0)
    else:
        sheet = np.concatenate([frames[d][0] for d in order], axis=1)
    return {"frames": {d: [Image.fromarray(np.ascontiguousarray(f)) for f in frames[d]] for d in DIRECTIONS},
            "sheet": Image.fromarray(np.ascontiguousarray(sheet)), "cell": (width, cell_height), "order": order, "steps": steps,
            "height": max(f.shape[0] for f in standing)}
