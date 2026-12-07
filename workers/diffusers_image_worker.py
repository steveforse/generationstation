"""Picture worker for the desktop through Diffusers (CUDA): Z-Image Turbo, MOSS-Image and Krea 2 Turbo. Runs in the Qwen Image
worker's environment. It takes the Mac picture worker's inputs (workers/qwen_image_mflux_worker.py), so the Qwen Image plugin offers the
same form on both machines: the four shapes or a custom size, the step count, and for a model that restyles one, a starting
picture with a strength.

The model is loaded once when the worker starts and stays on the card; the text encoder runs on the card too, then the cached
working memory is handed back after each picture (the card may also drive the display).

Config options (from runtimes.json, per preset):
    family        "z-image" (ZImagePipeline, and ZImageImg2ImgPipeline for a starting picture), "moss" (MOSS-Image's own
                  pipeline, pipeline_moss_image.py in its folder) or "krea2" (Krea2Pipeline; its text encoder stays in system RAM,
                  because the 26 GB transformer and the 9 GB encoder do not fit on a 32 GB card together)
    model_dir     the model's Diffusers folder
    steps         denoising steps (default: Z-Image 9, MOSS-Image 50)
    guidance      guidance scale (default: Z-Image 0, it is distilled; MOSS-Image 3.0)
    negative      true if the model uses a negative prompt
    start_picture true if a starting picture may be given (Z-Image)
    max_side      the longest side allowed, in pixels (default 2048); Krea 2 on the RTX 5090 is held to 1536 to fit its estimate
    offload       true: keep the parts in system RAM and move each to the card as it runs (for a card the model does not fit)
    pixel_loras   Krea 2: the folder of the pixel-art LoRAs k2-pixel32/64/128.safetensors (e-n-v-y/Krea-2-Pixel-Art, MIT)
    content_filter  a folder with an image classifier whose labels include "nsfw" (Falconsai/nsfw_image_detection): a picture
                  it scores at or above content_filter_threshold (default 0.5) is not kept. Krea 2's licence requires a filter.
Inputs: prompt, size ("square" | "portrait" | "landscape" | "wide" | "custom" with width and height | "match picture" | "WxH"),
    picture ([{"path"}]) with strength (percent), steps, negative_prompt, seed; for Krea 2 with pixel_loras also pixel_art
    ("off" | "32" | "64" | "128") and colors (2-256, for the clean-up).
"""
import json
import random
import re
import time
from pathlib import Path

from gs_worker import serve

SHAPES = {"square": (1024, 1024), "portrait": (768, 1152), "landscape": (1152, 768), "wide": (1344, 768)}
DEFAULTS = {"z-image": {"steps": 9, "guidance": 0.0}, "moss": {"steps": 50, "guidance": 3.0},
            "krea2": {"steps": 8, "guidance": 0.0}}  # the models' own cards (Krea 2 Turbo is distilled)
PIXEL_SIZES = (32, 64, 128)
# The LoRAs' trigger word. The card: "64x64 works best without the trigger word", so it is added for 32 and 128 only.
TRIGGER = "pixel art"


def _size(text, width=None, height=None):
    text = str(text or "square").lower()
    if text in SHAPES:
        return SHAPES[text]
    if text == "custom":
        width, height = int(width or 1024), int(height or 1024)
    else:
        w, _, h = text.partition("x")
        width, height = int(w), int(h)
    if not (256 <= width <= 2048 and 256 <= height <= 2048):
        raise ValueError("Size must be between 256 and 2048 pixels on each side.")
    return width // 16 * 16, height // 16 * 16  # both models work in 16-pixel patches


def pixel_size(value):
    """The pixel-art LoRA asked for (32, 64 or 128), or None for none."""
    text = str(value or "off").lower()
    if text in ("off", "none", ""):
        return None
    if not text.isdigit() or int(text) not in PIXEL_SIZES:
        raise ValueError("Pixel art must be off, 32, 64 or 128.")
    return int(text)


def pixel_prompt(prompt, size):
    """The description as the LoRA likes it: "pixel art" first for the 32 and 128 LoRAs, unless it is already there."""
    if size in (32, 128) and TRIGGER not in prompt.lower():
        return f"{TRIGGER}\n\n{prompt}"
    return prompt


def fit_to_blocks(width, height, block):
    """Round a size down so it is a whole number of the LoRA's pixels."""
    return max(block, width // block * block), max(block, height // block * block)


ATTENTION = {"wq": "to_q", "wk": "to_k", "wv": "to_v", "wo": "to_out.0", "gate": "to_gate"}


def krea2_weight_name(module):
    """A Krea 2 LoRA's module name (Krea's own, as ai-toolkit and ComfyUI write it) to the Diffusers transformer weight it changes."""
    module = module.removeprefix("base_model.model.").removeprefix("diffusion_model.")
    found = re.fullmatch(r"blocks\.(\d+)\.attn\.(\w+)", module)
    if found and found[2] in ATTENTION:
        return f"transformer_blocks.{found[1]}.attn.{ATTENTION[found[2]]}.weight"
    found = re.fullmatch(r"txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+)\.attn\.(\w+)", module)
    if found and found[3] in ATTENTION:
        return f"text_fusion.{found[1]}.{found[2]}.attn.{ATTENTION[found[3]]}.weight"
    raise ValueError(f"The LoRA changes {module}, which this worker does not know how to merge.")


class PixelLoras:
    """The pixel-art LoRAs merged into the transformer one at a time. They are DoRA (each layer has a magnitude vector), which
    Diffusers cannot load for Krea 2, so each is merged by hand: W' = m * (W + B A) / ||W + B A||, the norm taken per output
    row, at scale 1 (ai-toolkit's rank 32 with no alpha). Switching LoRAs first puts back the layers the last one changed, read
    again from the model's own files, so no second copy of the weights is kept in memory."""

    def __init__(self, torch, transformer, model_dir, lora_dir):
        self.torch, self.lora_dir, self.current = torch, Path(lora_dir), None
        self.params = dict(transformer.named_parameters())
        folder = Path(model_dir) / "transformer"
        index = folder / "diffusion_pytorch_model.safetensors.index.json"
        self.shards = ({name: folder / shard for name, shard in json.loads(index.read_text())["weight_map"].items()}
                       if index.exists() else None)
        self.single = folder / "diffusion_pytorch_model.safetensors"
        self.changed = []
        for size in PIXEL_SIZES:
            if not (self.lora_dir / f"k2-pixel{size}.safetensors").is_file():
                raise FileNotFoundError(f"k2-pixel{size}.safetensors is not in {self.lora_dir}")

    def use(self, size):
        if size == self.current:
            return
        torch = self.torch
        from safetensors import safe_open
        from safetensors.torch import load_file
        with torch.no_grad():
            by_shard = {}
            for name in self.changed:
                by_shard.setdefault(self.shards[name] if self.shards else self.single, []).append(name)
            for shard, names in by_shard.items():
                with safe_open(str(shard), "pt", device="cpu") as weights:
                    for name in names:
                        self.params[name].copy_(weights.get_tensor(name))
            self.changed, self.current = [], None
            if size is None:
                return
            lora = load_file(str(self.lora_dir / f"k2-pixel{size}.safetensors"))
            for key in [k for k in lora if k.endswith(".magnitude")]:
                stem = key.removesuffix(".magnitude")
                name = krea2_weight_name(stem)
                weight = self.params[name]
                base = weight.float()
                down = lora[f"{stem}.lora_A.weight"].to(base.device, torch.float32)
                up = lora[f"{stem}.lora_B.weight"].to(base.device, torch.float32)
                merged = base + up @ down
                merged = lora[key].to(base.device, torch.float32)[:, None] * merged / merged.norm(dim=1, keepdim=True)
                weight.copy_(merged.to(weight.dtype))
                self.changed.append(name)
            self.current = size


def load_filter(folder, threshold):
    """The picture classifier that keeps a picture it rates as not safe for work from being saved (on the CPU: about 0.1 s)."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    model = AutoModelForImageClassification.from_pretrained(folder).eval()
    labels = {label.lower(): int(index) for index, label in model.config.id2label.items()}
    if "nsfw" not in labels:
        raise ValueError(f"The content filter in {folder} has no 'nsfw' label.")
    return {"processor": AutoImageProcessor.from_pretrained(folder), "model": model, "nsfw": labels["nsfw"], "threshold": threshold}


def unsafe_score(content_filter, torch, image):
    with torch.inference_mode():
        logits = content_filter["model"](**content_filter["processor"](images=image.convert("RGB"), return_tensors="pt")).logits
    return float(logits.softmax(-1)[0, content_filter["nsfw"]])


def load(config, log=print):
    import torch
    options = config.get("options") or {}
    family = options.get("family")
    if family not in DEFAULTS:
        raise ValueError(f"family must be one of {', '.join(DEFAULTS)}")
    started = time.perf_counter()
    model_dir = options["model_dir"]
    pixel = None
    if family == "z-image":
        from diffusers import ZImageImg2ImgPipeline, ZImagePipeline
        pipe = ZImagePipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        restyle = ZImageImg2ImgPipeline(**pipe.components) if options.get("start_picture") else None
    elif family == "krea2":
        from diffusers import Krea2Pipeline, Krea2Transformer2DModel
        # The transformer goes straight to the card (no 26 GB copy in system RAM on the way); the text encoder stays in RAM.
        transformer = Krea2Transformer2DModel.from_pretrained(model_dir, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                              device_map="cuda")
        pipe = Krea2Pipeline.from_pretrained(model_dir, transformer=transformer, torch_dtype=torch.bfloat16)
        pipe.vae.to("cuda")
        # Decoding in tiles: the peak at 1024x1024 falls from 29.3 to 25.6 GiB, with the same picture (0.2 of 255 apart on average).
        pipe.vae.enable_tiling()
        restyle = None
        if options.get("pixel_loras"):
            pixel = PixelLoras(torch, pipe.transformer, model_dir, options["pixel_loras"])
    else:
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16, custom_pipeline="pipeline_moss_image", trust_remote_code=True)
        restyle = None
    if options.get("offload"):
        pipe.enable_model_cpu_offload()
        if restyle is not None:
            restyle.enable_model_cpu_offload()
    elif family != "krea2":
        pipe.to("cuda")
    content_filter = None
    if options.get("content_filter"):
        content_filter = load_filter(options["content_filter"], float(options.get("content_filter_threshold", 0.5)))
    log(f"[worker] {family} loaded in {time.perf_counter() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the card")
    return {"torch": torch, "pipe": pipe, "restyle": restyle, "family": family,
            "steps": int(options.get("steps") or DEFAULTS[family]["steps"]),
            "guidance": float(options.get("guidance", DEFAULTS[family]["guidance"])), "negative": bool(options.get("negative")),
            "pixel": pixel, "filter": content_filter, "max_side": int(options.get("max_side") or 2048)}


def render(model, inputs, on_step=None):
    from PIL import Image
    torch = model["torch"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    steps = int(inputs.get("steps") or model["steps"])
    pixel = pixel_size(inputs.get("pixel_art")) if model.get("pixel") is not None else None
    picture_path = (inputs.get("picture") or [{}])[0].get("path")
    picture = Image.open(picture_path).convert("RGB") if picture_path and model["restyle"] is not None else None
    if str(inputs.get("size") or "").lower() == "match picture" and picture is not None:
        width, height = _size(f"{min(2048, max(256, picture.width))}x{min(2048, max(256, picture.height))}")
    else:
        width, height = _size(inputs.get("size"), inputs.get("width"), inputs.get("height"))
    if max(width, height) > model.get("max_side", 2048):
        raise ValueError(f"This model makes pictures up to {model['max_side']} pixels on a side.")
    prompt = inputs["prompt"]
    if pixel is not None:
        import pixel_art
        width, height = fit_to_blocks(width, height, pixel_art.BLOCK[pixel])
        prompt = pixel_prompt(prompt, pixel)
    if model.get("pixel") is not None:
        model["pixel"].use(pixel)
    args = {"prompt": prompt, "width": width, "height": height, "num_inference_steps": steps,
            "guidance_scale": model["guidance"], "generator": torch.Generator("cuda").manual_seed(seed)}
    if model["negative"] and inputs.get("negative_prompt"):
        args["negative_prompt"] = inputs["negative_prompt"]
    pipe = model["pipe"]
    strength = None
    if picture is not None:
        strength = int(inputs.get("strength") or 20)
        pipe = model["restyle"]
        args.update(image=picture.resize((width, height)), strength=max(0.05, min(1.0, 1 - strength / 100)))
    if model["family"] == "krea2":
        # The text encoder is in system RAM: read the description there and hand the result to the card.
        embeds, mask = pipe.encode_prompt(args.pop("prompt"), device=torch.device("cpu"))
        args.update(prompt_embeds=embeds.to("cuda"), prompt_embeds_mask=mask.to("cuda"))
    if on_step and model["family"] in ("z-image", "krea2"):  # MOSS-Image's pipeline takes no step callback
        def step_end(pipeline, index, timestep, tensors):
            on_step(index + 1, steps)
            return tensors
        args["callback_on_step_end"] = step_end
    with torch.inference_mode():
        image = pipe(**args).images[0]
    details = {"seed": seed, "steps": steps, "width": width, "height": height}
    if pixel is not None:
        details.update(pixel_art=pixel, prompt_sent=prompt)
    if strength is not None:
        details["strength"] = strength
    return image, details


def generate(model, inputs, job):
    job.report("Reading the description")
    started = time.perf_counter()
    torch = model["torch"]
    try:
        image, details = render(model, inputs, lambda done, total: job.report(f"Painting, step {done} of {total}"))
    except BaseException:
        torch.cuda.empty_cache()  # a cancel or error mid-picture: give the memory back
        raise
    if model.get("filter") is not None:
        score = unsafe_score(model["filter"], torch, image)
        details["content_filter"] = round(score, 3)
        if score >= model["filter"]["threshold"]:
            torch.cuda.empty_cache()
            raise ValueError(f"The content filter held this picture back ({score:.0%} likely not safe for work), so it was not "
                             "kept. Change the description and try again.")
    shown = image
    if details.get("pixel_art"):
        import pixel_art
        job.report("Cleaning up the pixels")
        colors = int(inputs.get("colors") or 24)
        if not 2 <= colors <= 256:
            raise ValueError("Colours must be between 2 and 256.")
        small, shown = pixel_art.clean(image, pixel_art.BLOCK[details["pixel_art"]], colors)
        details["colors"] = colors
        shown.save(job.output(f"pixel-art-{details['seed']}.png", "image/png"))
        small.save(job.output(f"pixel-art-{details['seed']}-{small.width}x{small.height}.png", "image/png"))
    else:
        image.save(job.output(f"picture-{details['seed']}.png", "image/png"))  # pixel art keeps only its two finished files
    job.detail(**details)
    job.thumbnail(shown, size=1024)
    print(f"[worker] picture {details['width']}x{details['height']}, {details['steps']} steps: {time.perf_counter() - started:.1f} s, "
          f"peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    job.report(f"Done in {time.perf_counter() - started:.0f} s, seed {details['seed']}")


if __name__ == "__main__":
    serve(load, generate, cleanup=lambda model: model["torch"].cuda.empty_cache())
