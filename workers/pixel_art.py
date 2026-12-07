"""Clean pixel art from a picture drawn with a pixel-art LoRA: what the Krea 2 Pixel Art Refiner (envy-ai's ComfyUI node, MIT)
does, rewritten here with numpy and Pillow.

1. Reduce the picture to a few colours: weighted k-means in OKLab over its distinct colours (seeded with the most common colour,
   then each next seed the colour farthest from the seeds so far, weighted by the square root of its count), 12 rounds.
2. Collapse the grid: each block of `block` x `block` pixels becomes the colour most of its pixels have (a tie goes to the
   block's centre pixel if it is one of the tied colours). No averaging, so no new colours appear.
3. Give back the small picture (one pixel per block) and the same scaled back up with hard edges.

The LoRA puts a logical pixel on a fixed grid (1024 / 32, 64 or 128 screen pixels on a 1024-pixel side), so the blocks are known
and nothing has to guess where the rows and columns are.
"""
import numpy as np
from PIL import Image

# Each LoRA's logical pixel, in screen pixels: the LoRAs were trained on 1024x1024 pictures of 32, 64 or 128 logical pixels.
BLOCK = {32: 32, 64: 16, 128: 8}


def _linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gamma(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def to_oklab(rgb):
    """sRGB colours (n, 3), 0-255, to OKLab (Björn Ottosson's matrices)."""
    r, g, b = _linear(np.asarray(rgb, np.float64) / 255.0).T
    l = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack([0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
                     1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
                     0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s], axis=1)


def from_oklab(lab):
    L, a, b = np.asarray(lab, np.float64).T
    l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = np.stack([4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                    -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s], axis=1)
    return np.clip(np.round(_gamma(rgb) * 255), 0, 255).astype(np.uint8)


def _nearest(points, centres):
    return ((points[:, None, :] - centres[None, :, :]) ** 2).sum(2).argmin(1)


def reduce_colors(pixels, colors=24, rounds=12):
    """An (h, w, 3) uint8 picture with at most `colors` colours, as (palette (k, 3) uint8, index (h, w) of each pixel)."""
    flat = pixels.reshape(-1, 3)
    unique, inverse, counts = np.unique(flat, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    if len(unique) <= colors:
        return unique.astype(np.uint8), inverse.reshape(pixels.shape[:2])
    lab, weight = to_oklab(unique), counts.astype(np.float64)
    seeds = [int(np.argmax(weight))]
    distance = ((lab - lab[seeds[0]]) ** 2).sum(1)
    for _ in range(colors - 1):
        seeds.append(int(np.argmax(distance * np.sqrt(weight))))
        distance = np.minimum(distance, ((lab - lab[seeds[-1]]) ** 2).sum(1))
    centres = lab[seeds].copy()
    for _ in range(rounds):
        label = _nearest(lab, centres)
        total = np.zeros_like(centres)
        np.add.at(total, label, lab * weight[:, None])
        mass = np.bincount(label, weights=weight, minlength=len(centres))
        filled = mass > 0  # an empty cluster keeps its centre
        centres[filled] = total[filled] / mass[filled, None]
    # Map each colour to the nearest rounded palette colour, which is what the picture will hold (two centres may round to one).
    palette = np.unique(from_oklab(centres), axis=0)
    label = _nearest(lab, to_oklab(palette))
    return palette, label[inverse].reshape(pixels.shape[:2])


def collapse(index, block, palette_size):
    """The most common palette index in each `block` x `block` block of an (h, w) index picture; h and w are multiples of block."""
    h, w = index.shape
    rows, cols = h // block, w // block
    blocks = index.reshape(rows, block, cols, block).transpose(0, 2, 1, 3).reshape(rows * cols, block * block)
    offsets = np.arange(rows * cols)[:, None] * palette_size
    counts = np.bincount((blocks + offsets).ravel(), minlength=rows * cols * palette_size).reshape(rows * cols, palette_size)
    best = counts.argmax(1)
    centre = blocks[:, (block // 2) * block + block // 2]
    centre_tied = counts[np.arange(len(centre)), centre] == counts[np.arange(len(best)), best]
    return np.where(centre_tied, centre, best).reshape(rows, cols)


def clean(image, block, colors=24):
    """(small, large): the picture as one pixel per block, and the same at the original size with hard edges."""
    pixels = np.asarray(image.convert("RGB"))
    h, w = pixels.shape[:2]
    if h % block or w % block:
        raise ValueError(f"The picture ({w}x{h}) is not a whole number of {block}-pixel blocks.")
    palette, index = reduce_colors(pixels, colors)
    small = Image.fromarray(palette[collapse(index, block, len(palette))])
    return small, small.resize((w, h), Image.NEAREST)
