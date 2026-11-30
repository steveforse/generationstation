"""Picture worker for the Windows desktop through Diffusers (CUDA): Z-Image Turbo and MOSS-Image. Runs in the Qwen Image worker's
environment. It takes the Mac picture worker's inputs (workers/qwen_image_mflux_worker.py), so the Qwen Image plugin offers the
same form on both machines: the four shapes or a custom size, the step count, and for a model that restyles one, a starting
picture with a strength.

The model is loaded once when the worker starts and stays on the card; the text encoder runs on the card too, then the cached
working memory is handed back after each picture (the card may also drive the display).

Config options (from runtimes.json, per preset):
    family        "z-image" (ZImagePipeline, and ZImageImg2ImgPipeline for a starting picture) or "moss" (MOSS-Image's own
                  pipeline, pipeline_moss_image.py in its folder)
    model_dir     the model's Diffusers folder
    steps         denoising steps (default: Z-Image 9, MOSS-Image 50)
    guidance      guidance scale (default: Z-Image 0, it is distilled; MOSS-Image 3.0)
    negative      true if the model uses a negative prompt
    start_picture true if a starting picture may be given (Z-Image)
    offload       true: keep the parts in system RAM and move each to the card as it runs (for a card the model does not fit)
Inputs: prompt, size ("square" | "portrait" | "landscape" | "wide" | "custom" with width and height | "match picture" | "WxH"),
    picture ([{"path"}]) with strength (percent), steps, negative_prompt, seed.
"""
import random
import time

from gs_worker import serve

SHAPES = {"square": (1024, 1024), "portrait": (768, 1152), "landscape": (1152, 768), "wide": (1344, 768)}
DEFAULTS = {"z-image": {"steps": 9, "guidance": 0.0}, "moss": {"steps": 50, "guidance": 3.0}}  # the models' own cards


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


def load(config, log=print):
    import torch
    options = config.get("options") or {}
    family = options.get("family")
    if family not in DEFAULTS:
        raise ValueError(f"family must be one of {', '.join(DEFAULTS)}")
    started = time.perf_counter()
    model_dir = options["model_dir"]
    if family == "z-image":
        from diffusers import ZImageImg2ImgPipeline, ZImagePipeline
        pipe = ZImagePipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        restyle = ZImageImg2ImgPipeline(**pipe.components) if options.get("start_picture") else None
    else:
        from diffusers import DiffusionPipeline
        pipe = DiffusionPipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16, custom_pipeline="pipeline_moss_image", trust_remote_code=True)
        restyle = None
    if options.get("offload"):
        pipe.enable_model_cpu_offload()
        if restyle is not None:
            restyle.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    log(f"[worker] {family} loaded in {time.perf_counter() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the card")
    return {"torch": torch, "pipe": pipe, "restyle": restyle, "family": family,
            "steps": int(options.get("steps") or DEFAULTS[family]["steps"]),
            "guidance": float(options.get("guidance", DEFAULTS[family]["guidance"])), "negative": bool(options.get("negative"))}


def render(model, inputs, on_step=None):
    from PIL import Image
    torch = model["torch"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    steps = int(inputs.get("steps") or model["steps"])
    picture_path = (inputs.get("picture") or [{}])[0].get("path")
    picture = Image.open(picture_path).convert("RGB") if picture_path and model["restyle"] is not None else None
    if str(inputs.get("size") or "").lower() == "match picture" and picture is not None:
        width, height = _size(f"{min(2048, max(256, picture.width))}x{min(2048, max(256, picture.height))}")
    else:
        width, height = _size(inputs.get("size"), inputs.get("width"), inputs.get("height"))
    args = {"prompt": inputs["prompt"], "width": width, "height": height, "num_inference_steps": steps,
            "guidance_scale": model["guidance"], "generator": torch.Generator("cuda").manual_seed(seed)}
    if model["negative"] and inputs.get("negative_prompt"):
        args["negative_prompt"] = inputs["negative_prompt"]
    pipe = model["pipe"]
    strength = None
    if picture is not None:
        strength = int(inputs.get("strength") or 20)
        pipe = model["restyle"]
        args.update(image=picture.resize((width, height)), strength=max(0.05, min(1.0, 1 - strength / 100)))
    if on_step and model["family"] == "z-image":  # MOSS-Image's pipeline takes no step callback
        def step_end(pipeline, index, timestep, tensors):
            on_step(index + 1, steps)
            return tensors
        args["callback_on_step_end"] = step_end
    with torch.inference_mode():
        image = pipe(**args).images[0]
    details = {"seed": seed, "steps": steps, "width": width, "height": height}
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
    image.save(job.output(f"picture-{details['seed']}.png", "image/png"))
    job.detail(**details)
    job.thumbnail(image, size=1024)
    print(f"[worker] picture {details['width']}x{details['height']}, {details['steps']} steps: {time.perf_counter() - started:.1f} s, "
          f"peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    job.report(f"Done in {time.perf_counter() - started:.0f} s, seed {details['seed']}")


if __name__ == "__main__":
    serve(load, generate, cleanup=lambda model: model["torch"].cuda.empty_cache())
