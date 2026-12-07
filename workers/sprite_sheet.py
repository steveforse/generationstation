"""Eight walking directions from a five-view turnaround (front, three-quarter front, side, three-quarter back, back), drawn as
clean pixel art at true size on a plain background.

1. The background (the most common colour on the border) is made transparent: everywhere it joins the edge, and the closed
   gaps of it inside a figure (between an arm and the body, between the legs), down to single pixels: in the sheets tried, a
   lone background pixel inside a figure was a gap, not a highlight.
2. The figures are the runs of columns that hold something, left to right; a run much smaller than the biggest is a speck.
   Figures that touch (a hand on the next one's arm, at the smaller size) are split at the thinnest column of the widest run.
3. Which way the turned views face is given: Krea 2 drew them facing right in every turnaround tried, and the prompt asks for
   that. Reading it from the silhouette was tried and dropped: the feet lean either way, and at 45 pixels tall the head's lean is
   a fraction of a pixel.
4. The three turned views are mirrored for the other side, every figure is put on a cell of one size (feet on the bottom row,
   centred), and the cells are laid out in the order asked for.
"""
from collections import deque

import numpy as np
from PIL import Image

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


def _cell(figure, width, height):
    cell = np.zeros((height, width, 4), np.uint8)
    h, w = figure.shape[:2]
    x = (width - w) // 2
    cell[height - h:, x:x + w] = figure
    return cell


def build(turnaround, turned="right", layout="row"):
    """From a true-size turnaround picture (PIL, five figures on a plain background) whose turned views face `turned`:
    {"frames": {direction: RGBA image}, "sheet": RGBA image, "cell": (w, h), "order": directions in sheet order}."""
    if layout not in LAYOUTS:
        raise SpriteError(f"Layout must be one of {', '.join(LAYOUTS)}.")
    found = figures(clear_background(np.asarray(turnaround.convert("RGB"))), count=5)
    if len(found) != 5:
        raise SpriteError(f"The model drew {len(found)} figures where five views were asked for (or some touch). Try another seed.")
    if turned not in ("right", "left"):
        raise SpriteError("The turned views face right or left.")
    width = max(f.shape[1] for f in found) + 2  # a clear column each side, so mirrored cells line up
    height = max(f.shape[0] for f in found)
    cells = [_cell(f, width, height) for f in found]
    front, three_front, side, three_back, back = cells
    near, far = ("E", "W") if turned == "right" else ("W", "E")
    frames = {"S": front, "N": back,
              "S" + near: three_front, near: side, "N" + near: three_back,
              "S" + far: three_front[:, ::-1], far: side[:, ::-1], "N" + far: three_back[:, ::-1]}
    order = LAYOUTS[layout]
    sheet = np.concatenate([frames[d] for d in order], axis=1)
    return {"frames": {d: Image.fromarray(np.ascontiguousarray(frames[d])) for d in DIRECTIONS},
            "sheet": Image.fromarray(sheet), "cell": (width, height), "order": order}
