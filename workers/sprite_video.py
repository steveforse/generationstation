"""Walk cycles and turnarounds filmed by a video model and made back into pixel art (the Sprite sheet's video options).

A figure is enlarged a whole number of times (k) onto a white 1280x704 picture, so each of its pixels is a k x k block, and
the video model (MiniMax H3, given that picture as both first and last frame) films it walking on the spot or turning round.
Each frame is read back on the same grid: a block's median colour, white blocks cleared, every other block moved to the
nearest of the sprite's own colours (in OKLab), and specks not joined to the figure dropped. In tests (2026-12-07) H3 kept
the figure in place, the camera still and the background white, and ended on the first frame, so a clip loops.

Then for a walk, the stretch of the clip between two frames with the same silhouette is one cycle, and a few frames are
taken from it evenly; for a turn, the views are the frames at the right points of the circle (the widest silhouettes face
the viewer or away, the narrowest are side views).
"""
import numpy as np
from PIL import Image
from pixel_art import to_oklab
from sprite_sheet import _regions, crop

WIDTH, HEIGHT = 1280, 704
FILL_HEIGHT, FILL_WIDTH = 0.8, 0.45  # the most of the picture the enlarged figure takes (room for strides and turns)


def canvas(figure):
    """The figure (RGBA array) enlarged k times, centred on a white WIDTHxHEIGHT picture: (RGB image, grid), where grid is
    {"k", "x", "y"}, the enlargement and where the figure's top-left block starts."""
    h, w = figure.shape[:2]
    k = max(1, min(int(HEIGHT * FILL_HEIGHT) // h, int(WIDTH * FILL_WIDTH) // w))
    big = Image.fromarray(np.ascontiguousarray(figure)).resize((w * k, h * k), Image.NEAREST)
    x, y = (WIDTH - w * k) // 2, (HEIGHT - h * k) // 2
    picture = Image.new("RGB", (WIDTH, HEIGHT), (255, 255, 255))
    picture.paste(big, (x, y), big)
    return picture, {"k": k, "x": x, "y": y}


def read_frames(path):
    """Every frame of a video file as an RGB array."""
    import av
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def _clean(opaque):
    """The opaque mask without specks: regions under 2% of the biggest (and under 12 pixels) go."""
    regions = list(_regions(opaque))
    if not regions:
        return opaque
    biggest = max(len(r) for r in regions)
    keep = np.zeros_like(opaque)
    for region in regions:
        if len(region) >= min(12, 0.02 * biggest) or len(region) == biggest:
            ys, xs = zip(*region)
            keep[ys, xs] = True
    return keep


def pixelate(frame, grid, colours):
    """A video frame back on the sprite's grid: an RGBA array of the whole picture at sprite size, clear where it is white,
    every other pixel the nearest of `colours` ((n, 3) uint8, the sprite's own)."""
    k, gx, gy = grid["k"], grid["x"] % grid["k"], grid["y"] % grid["k"]
    rows, cols = (frame.shape[0] - gy) // k, (frame.shape[1] - gx) // k
    blocks = frame[gy:gy + rows * k, gx:gx + cols * k].reshape(rows, k, cols, k, 3)
    median = np.median(blocks, axis=(1, 3))
    opaque = _clean(median.min(2) < 215)
    out = np.zeros((rows, cols, 4), np.uint8)
    if opaque.any():
        lab, pal = to_oklab(median[opaque]), to_oklab(colours)
        nearest = ((lab[:, None, :] - pal[None, :, :]) ** 2).sum(2).argmin(1)
        out[opaque, :3] = colours[nearest]
        out[opaque, 3] = 255
    return out


def colours_of(*figures):
    """The distinct colours of the opaque pixels of some RGBA arrays, (n, 3) uint8."""
    pixels = np.concatenate([f[f[:, :, 3] > 0][:, :3] for f in figures])
    return np.unique(pixels, axis=0)


def _edge(opaque):
    """The opaque pixels with a clear (or outside) 4-neighbour."""
    p = np.pad(opaque, 1)
    return opaque & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def _lightness(rgb):
    """OKLab lightness of RGB colours (any leading shape)."""
    if not rgb.size:
        return np.zeros(rgb.shape[:-1])
    return to_oklab(rgb.reshape(-1, 3).astype(np.float32))[:, 0].reshape(rgb.shape[:-1])


DARK = 0.35  # OKLab lightness under which an edge pixel counts as outline


def outline_of(*figures):
    """The sprite's outline, when at least 70% of its edge pixels are dark (else None): {"colour": its commonest dark edge
    colour, "keep": the colours making up at least 3% of its edges (a cape drawn without an outline keeps its red)}."""
    edges = np.concatenate([f[_edge(f[:, :, 3] > 0)][:, :3] for f in figures])
    if not len(edges):
        return None
    dark = edges[_lightness(edges) < DARK]
    if len(dark) < 0.7 * len(edges):
        return None
    values, counts = np.unique(dark, axis=0, return_counts=True)
    common, shares = np.unique(edges, axis=0, return_counts=True)
    return {"colour": values[counts.argmax()], "keep": common[shares >= 0.03 * len(edges)]}


def restore_outline(frame, outline):
    """A filmed frame with its outline put back. Where H3 moves a limb it blurs the edge into the white background, so
    edge pixels come back light and speckled where the sprite had a dark outline: light edge pixels in a colour the
    sprite does not have on its own edges take the outline colour, and one-pixel spurs (with at most one opaque
    neighbour) go."""
    if outline is None:
        return frame
    out = frame.copy()
    opaque = out[:, :, 3] > 0
    p = np.pad(opaque, 1)
    neighbours = p[:-2, 1:-1].astype(int) + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    out[opaque & (neighbours <= 1)] = 0
    edge = _edge(out[:, :, 3] > 0)
    rgb = out[edge][:, :3]
    kept = (rgb[:, None, :] == outline["keep"][None, :, :]).all(2).any(1) if len(outline["keep"]) else np.zeros(len(rgb), bool)
    wrong = edge.copy()
    wrong[edge] = (_lightness(rgb) >= DARK) & ~kept
    out[wrong, :3] = outline["colour"]
    return out


def _mismatch(a, b):
    """How different two frames on the same grid are: the share of pixels that are clear in one and not the other, or
    clearly lighter or darker in one (by over a sixth of the range; nearby shades of one colour swap from frame to frame).
    Lightness counts, not just the outline: from the side, the two steps of a walk have the same outline and differ in
    which leg (drawn darker, being further away) is in front, so an outline alone would take one step for the whole cycle."""
    opaque_a, opaque_b = a[:, :, 3] > 0, b[:, :, 3] > 0
    luma = lambda f: f[:, :, :3].astype(np.int16) @ np.array([77, 150, 29], np.int16) // 256
    differ = (opaque_a != opaque_b) | (opaque_a & opaque_b & (np.abs(luma(a) - luma(b)) > 42))
    return float(np.mean(differ))


def find_cycle(frames, shortest=12, longest=40):
    """(start, end) of one walk cycle in a clip: the pair of frames, apart from the clip's first and last fifths (where H3
    eases in and out of the still picture), whose silhouettes match best; the shortest such pair when several match about
    as well. Matching compares colours (see _mismatch), so one step of a cycle does not pass for the whole."""
    n = len(frames)
    first, last = (n // 5, n - n // 5) if n >= 60 else (0, n)
    candidates = []
    for i in range(first, max(first + 1, last - shortest)):
        for j in range(i + shortest, min(last, i + longest + 1)):
            candidates.append((_mismatch(frames[i], frames[j]), i, j))
    if not candidates:
        raise ValueError("The clip is too short to find a walk cycle in.")
    best = min(c[0] for c in candidates)
    good = [c for c in candidates if c[0] <= best * 1.5 + 0.002]
    _, i, j = min(good, key=lambda c: (c[2] - c[1], c[0]))
    return i, j


def sample(frames, start, end, count):
    """`count` frames evenly spaced over frames[start:end] (end is the cycle's repeat, so it is left out)."""
    return [frames[start + round(step * (end - start) / count)] for step in range(count)]


def check_walk(walk, standing, heads=None):
    """Plain-language warnings about a walk (cropped frames) against its standing figure; empty when it looks right.
    Motion: how much of the silhouette changes from frame to frame. Loop: whether the last frame leads back into the first
    about as smoothly as the others follow each other. Size: the frames' height against the standing figure's. Sway (with
    `heads`, each frame's head column in the uncropped picture): how far the head moves sideways, against the figure's width."""
    warnings = []
    height, width = standing.shape[:2]

    def change(a, b):
        h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
        pa, pb = np.zeros((h, w), bool), np.zeros((h, w), bool)
        pa[h - a.shape[0]:, :a.shape[1]] = a[:, :, 3] > 0
        pb[h - b.shape[0]:, :b.shape[1]] = b[:, :, 3] > 0
        return float((pa != pb).sum()) / max(1, (pa | pb).sum())

    steps = [change(walk[i], walk[i + 1]) for i in range(len(walk) - 1)]
    motion = float(np.mean(steps)) if steps else 0.0
    if motion < 0.04:
        warnings.append("barely moves")
    seam = change(walk[-1], walk[0])
    if steps and seam > max(0.08, 2.5 * motion):
        warnings.append("jumps where the loop restarts")
    heights = [f.shape[0] for f in walk]
    if min(heights) < 0.85 * height or max(heights) > 1.12 * height:
        warnings.append(f"changes size ({min(heights)}-{max(heights)} pixels tall, standing {height})")
    if heads and max(heads) - min(heads) > max(2, 0.25 * width):
        warnings.append("sways sideways")
    return warnings


def walk_frames(clip, grid, colours, count, outline=None):
    """A walk from a clip of the figure walking on the spot: (`count` cropped frames of one cycle, the head's column in
    each frame before cropping). With `outline` (outline_of the sprite), each frame's outline is put back."""
    from sprite_sheet import head_column
    frames = [pixelate(f, grid, colours) for f in clip]
    start, end = find_cycle(frames)
    picked = [restore_outline(f, outline) for f in sample(frames, start, end, count)]
    heads = []
    for f in picked:
        cols = np.flatnonzero((f[:, :, 3] > 0).any(0))
        heads.append(head_column(crop(f)) + (cols[0] if len(cols) else 0))
    return [crop(f) for f in picked], heads


# The circle a turning clip goes round, from the view it starts on (H3 is asked to turn this way).
TURNS = {
    "side": ("E", "SE", "S", "SW", "W", "NW", "N", "NE"),     # facing right, it turns toward the viewer first
    "front": ("S", "SE", "E", "NE", "N", "NW", "W", "SW"),    # facing the viewer, it turns to its left (the viewer's right)
}


def turn_views(clip, grid, colours, start="side", outline=None):
    """The views of a turning clip: {direction: cropped frame} for all eight directions round the circle from `start`.
    The turn is taken to run evenly from the first frame that moves to the last that does; each view facing the viewer or
    away is moved to the widest silhouette near its time, each side view to the narrowest, and the diagonals sit halfway
    between their neighbours."""
    frames = [pixelate(f, grid, colours) for f in clip]
    n = len(frames)
    moving = [i for i in range(n) if _mismatch(frames[i], frames[0]) > 0.002]
    a, b = (moving[0], moving[-1]) if moving else (0, n - 1)
    widths = [int((f[:, :, 3] > 0).any(0).sum()) for f in frames]
    circle = TURNS[start]
    times = {}
    reach = max(2, (b - a) // 16)
    for index, direction in enumerate(circle + (circle[0],)):
        t = a + round(index * (b - a) / 8)
        if len(direction) == 1:  # facing the viewer, away, or a side: refine by silhouette width
            lo, hi = max(0, t - reach), min(n, t + reach + 1)
            pick = max if direction in ("S", "N") else min
            t = pick(range(lo, hi), key=lambda i: widths[i])
        times.setdefault(direction, t)
    for index, direction in enumerate(circle):
        if len(direction) == 2:
            before, after = circle[index - 1], (circle + (circle[0],))[index + 1]
            end = times[after] if index < 7 else b
            times[direction] = (times[before] + end) // 2
    return {d: crop(restore_outline(frames[t], outline)) for d, t in times.items()}, times
