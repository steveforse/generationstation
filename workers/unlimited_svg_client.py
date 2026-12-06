"""Unlimited-SVG's client inside WSL: asks the vLLM server (on a Unix socket; its TCP port did not answer in WSL here) to redraw
one picture as SVG, then makes the SVG safe and fits it to the picture. Run by unlimited_svg_linux_worker.py with the Python of the
vLLM environment (needs Pillow, httpx and resvg-py for the preview).

    client.py health SOCKET
    client.py convert SOCKET IMAGE OUT_SVG OUT_PREVIEW TEMPERATURE MAX_TOKENS SEED CANCEL_FILE

convert prints one JSON object per line: {"tokens": n} while it writes, then {"done": true, ...} or {"error": "..."}. It stops
when CANCEL_FILE appears (closing the stream makes vLLM abort the request).
"""
import base64
import io
import json
import re
import sys
import time
from pathlib import Path
from xml.etree import ElementTree

CANVAS = 2048  # the model card: the long edge to 2048, centred on a grey 2048 x 2048 canvas, no tiling
MAX_TOKENS = 30000  # the card's limit; the model's context is 32,768 with about 1,024 tokens of picture, so never more
SVG_NS = "http://www.w3.org/2000/svg"
XLINK = "{http://www.w3.org/1999/xlink}href"
# Elements that run code, load other documents or embed HTML; the model has no reason to write them.
WINDOWS_FONTS = [f"/mnt/c/Windows/Fonts/{name}" for name in ("arial.ttf", "arialbd.ttf", "ariali.ttf", "times.ttf", "timesbd.ttf",
                                                              "cour.ttf", "verdana.ttf", "georgia.ttf", "msyh.ttc")]
UNSAFE = {"script", "foreignObject", "iframe", "object", "embed", "audio", "video", "handler", "listener"}


def say(**fields):
    print(json.dumps(fields), flush=True)


def client(socket):
    import httpx
    return httpx.Client(transport=httpx.HTTPTransport(uds=socket), base_url="http://svg", timeout=httpx.Timeout(30, read=600))


def prepared(image_path):
    """The picture as the model expects it, and where the picture sits on the square canvas, as fractions."""
    from PIL import Image, ImageOps
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:  # transparent pixels on white, not black
            rgba = image.convert("RGBA")
            flat = Image.new("RGB", rgba.size, (255, 255, 255))
            flat.paste(rgba, mask=rgba.getchannel("A"))
            image = flat
        else:
            image = image.convert("RGB")
        width, height = image.size
        canvas = ImageOps.pad(image, (CANVAS, CANVAS), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG")
    return buffer.getvalue(), placement(width, height), (width, height)


def placement(width, height):
    """Where a width x height picture sits once padded to the square canvas: (left, top, width, height) as fractions."""
    w, h = width / max(width, height), height / max(width, height)
    return ((1 - w) / 2, (1 - h) / 2, w, h)


def safe(svg):
    """The SVG without scripts, event handlers, embedded documents or links outside it (javascript:, http: and the like)."""
    ElementTree.register_namespace("", SVG_NS)
    ElementTree.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ElementTree.fromstring(svg)
    removed = 0
    for parent in list(root.iter()):
        for child in list(parent):
            if child.tag.split("}")[-1] in UNSAFE:
                parent.remove(child)
                removed += 1
    for element in root.iter():
        if element.tag.split("}")[-1] == "style" and element.text and outside(element.text):
            element.text = ""
            removed += 1
        for name in list(element.attrib):
            local = name.split("}")[-1].lower()
            value = element.attrib[name].strip().lower()
            if local.startswith("on") or ((local == "href" or name == XLINK) and not value.startswith("#")) or outside(value):
                del element.attrib[name]
                removed += 1
    return root, removed


def outside(css):
    """Whether CSS or an attribute value reaches outside the SVG: url() to anything but an element in it, or @import."""
    css = css.lower()
    return "@import" in css or any(not target.strip(" '\"").startswith("#") for target in re.findall(r"url\(([^)]*)\)", css))


def fit(root, box, size):
    """Crop the SVG to the picture: the model draws on the square canvas, so its viewBox includes the grey margins."""
    view = root.get("viewBox")
    numbers = [float(n) for n in re.split(r"[\s,]+", view.strip())] if view else None
    if not numbers or len(numbers) != 4:
        width, height = float(re.sub(r"[^\d.]", "", root.get("width", "1024")) or 1024), float(re.sub(r"[^\d.]", "", root.get("height", "1024")) or 1024)
        numbers = [0.0, 0.0, width, height]
    x, y, w, h = numbers
    left, top, fw, fh = box
    crop = (x + left * w, y + top * h, fw * w, fh * h)
    root.set("viewBox", " ".join(f"{value:.6g}" for value in crop))
    root.set("width", str(size[0]))
    root.set("height", str(size[1]))
    root.set("preserveAspectRatio", "xMidYMid meet")


def preview(svg_text, path):
    import resvg_py
    from PIL import Image
    # The model writes text in Arial and the like, which WSL lacks; without a font resvg leaves text out of the preview.
    fonts = [str(path) for path in map(Path, WINDOWS_FONTS) if path.exists()]
    png = resvg_py.svg_to_bytes(svg_string=svg_text, width=480, font_files=fonts, font_family="Arial", sans_serif_family="Arial",
                                serif_family="Times New Roman", monospace_family="Courier New")
    with Image.open(io.BytesIO(bytes(png))) as image:
        flat = Image.new("RGB", image.size, (255, 255, 255))
        flat.paste(image.convert("RGBA"), mask=image.convert("RGBA").getchannel("A"))
        flat.thumbnail((480, 480))
        flat.save(path, quality=85)


def convert(socket, image_path, out_svg, out_preview, temperature, max_tokens, seed, cancel_file):
    png, box, size = prepared(image_path)
    body = {"model": "Unlimited-SVG", "stream": True, "max_tokens": max(1, min(max_tokens, MAX_TOKENS)), "temperature": temperature, "top_p": 1,
            "top_k": 0, "repetition_penalty": 1, "seed": seed, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png).decode("ascii")}},
                {"type": "text", "text": "<image> SVG:"}]}]}
    parts, tokens, finish, started, last = [], 0, None, time.perf_counter(), 0.0
    cancel = Path(cancel_file)
    with client(socket) as http, http.stream("POST", "/v1/chat/completions", json=body) as response:
        if response.status_code != 200:
            say(error=f"The server refused the picture ({response.status_code}): {response.read().decode('utf-8', 'replace')[:300]}")
            return 1
        for line in response.iter_lines():
            if cancel.exists():
                say(error="cancelled")
                return 2
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            for choice in chunk.get("choices") or []:
                parts.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
                tokens += 1
            if chunk.get("usage"):
                tokens = chunk["usage"].get("completion_tokens", tokens)
            now = time.perf_counter()
            if now - last > 1:
                say(tokens=tokens)
                last = now
    seconds = time.perf_counter() - started
    raw = "".join(parts)
    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match is None:
        Path(out_svg).with_suffix(".txt").write_text(raw, encoding="utf-8")
        if finish == "length":
            say(error=f"The drawing reached the length limit ({tokens:,} tokens) before it was finished. Raise the length limit, "
                      "or lower the looseness.")
        else:
            say(error=f"No complete SVG came back ({tokens:,} tokens). Try a lower looseness, or a simpler picture.")
        return 1
    root, removed = safe(match.group())
    fit(root, box, size)
    text = ElementTree.tostring(root, encoding="unicode")
    Path(out_svg).write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + text + "\n", encoding="utf-8")
    try:
        preview(text, out_preview)
        made_preview = True
    except Exception as exc:  # noqa: BLE001 - the SVG is the result; a preview is a nicety
        print(f"preview failed: {exc}", file=sys.stderr)
        made_preview = False
    say(done=True, tokens=tokens, seconds=round(seconds, 1), removed=removed, preview=made_preview,
        elements=sum(1 for _ in root.iter()), width=size[0], height=size[1])
    return 0


def health(socket):
    try:
        with client(socket) as http:
            return 0 if http.get("/health", timeout=4).status_code == 200 else 1
    except Exception:  # noqa: BLE001 - not answering yet
        return 1


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "health":
        sys.exit(health(sys.argv[2]))
    socket, image, out_svg, out_preview, temperature, max_tokens, seed, cancel_file = sys.argv[2:10]
    sys.exit(convert(socket, image, out_svg, out_preview, float(temperature), int(max_tokens), int(seed), cancel_file))
