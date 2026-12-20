"""Video worker for the Windows desktop through Diffusers (CUDA): Wan 2.2 TI2V 5B and LTX-2.5 (distilled, with sound). Runs in the
Qwen Image worker's environment. It takes the Mac workers' inputs (workers/wan_mlx_worker.py, workers/ltx_mlx_worker.py), so the
Wan and LTX plugins offer the same form on both machines.

LTX-2.5's distilled transformer (36 GB in BF16) and its Gemma text encoder (23 GB) do not fit the RTX 5090 together, or the
transformer alone. The transformer is Lightricks' own NVFP4 build (`transformer_nvfp4`, 18.7 GB, ComfyUI's layout, read into
torchao NVFP4 layers: real 4-bit maths on an RTX 50-series card); without it, the BF16 transformer is quantised to FP8 weights
as it loads. The text encoder stays BF16, and each part is moved to the card only while it runs. "quick" is one pass at about 700 pixels wide; "sharp" is LTX's two-stage recipe: a pass at half
size, its x2 latent upsampler, and three steps at full size.

The model is loaded once when the worker starts and stays resident (on the card, or in system RAM with `offload`); the cached
working memory is handed back after each clip.

Config options (from runtimes.json, per preset):
    family     "wan" (WanPipeline, and WanImageToVideoPipeline for a first frame) or "ltx" (LTX2Pipeline, and
               LTX2ConditionPipeline for a first and last frame)
    model_dir  the model's Diffusers folder (Wan-AI/Wan2.2-TI2V-5B-Diffusers, Lightricks/LTX-2.5-Diffusers without its
               full transformer and prompt enhancer)
    steps      denoising steps (default 50, Wan's own)
    guidance   guidance scale (default 5.0, Wan's own)
    offload    true: keep the parts in system RAM and move each to the card as it runs
    vae_tiling true: decode the video in tiles (less memory, a little slower)
    transformer_nvfp4  ltx: Lightricks' ltx-2.5-22b-distilled-transformer-nvfp4.safetensors (from Lightricks/LTX-2.5)
    quantize   ltx without transformer_nvfp4: "fp8" (default) or "none"
Inputs: prompt, image ([{"path"}], optional: the first frame), shape ("landscape" | "portrait" | "square"),
    length (whole seconds; older jobs a key of FRAMES), negative_prompt, seed; ltx also last ([{"path"}], optional) and quality ("quick" | "sharp").
"""
import random
import time

from gs_worker import serve

FPS = 24
SIZES = {"landscape": (1280, 704), "portrait": (704, 1280), "square": (960, 960)}  # Wan 2.2 TI2V's 720p shapes
FRAMES = {"very short": 17, "short": 33, "2 seconds": 49, "3 seconds": 73, "5 seconds": 121}  # the Wan plugin's table (4n+1)
# Wan's own default negative prompt (in Chinese, as its repository ships it), used when none is given
NEGATIVE = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
            "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


LTX_SIZES = {"quick": {"landscape": (704, 448), "portrait": (448, 704), "square": (576, 576)},
             "sharp": {"landscape": (1280, 704), "portrait": (704, 1280), "square": (768, 768)}}  # the Mac's sizes
LTX_FRAMES = {"2 seconds": 49, "4 seconds": 97, "5 seconds": 121}  # 8n+1


def frames_for(length, table, multiple, top):
    """Frames for a length: an older named choice from the table, or whole seconds (the forms since 2026-12-16) as the
    nearest multiple x n + 1 at 24 fps, at most `top`."""
    if isinstance(length, str) and length in table:
        return table[length]
    seconds = float(str(length).split()[0])
    if not 0 < seconds <= 60:
        raise ValueError(f"The length must be a number of seconds, not {length!r}.")
    return min(multiple * max(round(seconds * FPS / multiple), 1) + 1, top)


LTX_UNGUIDED = {"guidance_scale": 1.0, "audio_guidance_scale": 1.0, "stg_scale": 0.0, "audio_stg_scale": 0.0,
                "modality_scale": 1.0, "audio_modality_scale": 1.0}  # the distilled model runs unguided (its card)


def fp8_by_block(module, log=print):
    """FP8 weight-only quantisation of a module's large linear layers, one child at a time on the card, then back in RAM."""
    import torch
    from torchao.quantization import Float8WeightOnlyConfig, quantize_
    config = Float8WeightOnlyConfig()
    big = lambda m, n: isinstance(m, torch.nn.Linear) and m.in_features % 16 == 0 and m.out_features % 16 == 0 and m.in_features * m.out_features >= 1 << 20

    def walk(parent):
        for child in parent.children():
            size = sum(p.numel() for p in child.parameters())
            if size > 2e9 and len(list(child.children())) > 0:
                walk(child)  # too big to hold on the card whole: go a level down
            elif size > 0:
                child.to("cuda")
                quantize_(child, config, filter_fn=big)
                child.to("cpu")
    walk(module)
    torch.cuda.empty_cache()


def load_ltx_nvfp4(path, model_dir, dtype):
    """Lightricks' NVFP4 distilled transformer (original LTX names, ComfyUI's NVFP4 layout) as Diffusers' LTX-2 model, in RAM.
    Names go through Diffusers' own LTX-2 converter, plus LTX-2.5's prompt modulation (prompt_adaln_single -> prompt_adaln);
    the text connectors in the file are dropped (Diffusers loads its own `connectors`)."""
    import json
    from pathlib import Path

    import torch
    from accelerate import init_empty_weights
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.loaders.single_file_utils import convert_ltx2_transformer_to_diffusers
    from safetensors import safe_open
    from safetensors.torch import load_file

    from comfy_nvfp4 import nvfp4_linear

    if torch.cuda.get_device_capability() < (10, 0):
        raise RuntimeError("LTX-2.5's NVFP4 transformer needs an RTX 50-series card (4-bit NVFP4 maths).")
    with safe_open(str(path), "pt") as handle:
        quantized = list(json.loads(handle.metadata()["_quantization_metadata"])["layers"])

    def new_name(key):
        key = next(iter(convert_ltx2_transformer_to_diffusers({key: None})), None)
        return key and key.replace("prompt_adaln_single.", "prompt_adaln.")

    raw = load_file(str(path), device="cpu")
    with init_empty_weights():
        model = LTX2VideoTransformer3DModel.from_config(LTX2VideoTransformer3DModel.load_config(str(Path(model_dir) / "transformer")))
    for name in quantized:
        target = new_name(name + ".weight")[: -len(".weight")]
        parent, _, child = target.rpartition(".")
        raw.pop(name + ".input_scale", None)
        layer = nvfp4_linear(raw.pop(name + ".weight"), raw.pop(name + ".weight_scale"), raw.pop(name + ".weight_scale_2"),
                             raw.pop(name + ".bias", None), dtype)
        setattr(model.get_submodule(parent), child, layer)
    state = {}
    for key, value in raw.items():
        target = new_name(key)
        if target is not None:  # None: the text connectors
            state[target] = value.to(dtype)
    del raw
    _, unexpected = model.load_state_dict(state, strict=False, assign=True)
    on_meta = [name for name, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    if unexpected or on_meta:
        raise ValueError(f"The NVFP4 file does not match the model: unexpected {unexpected[:5]}, missing {on_meta[:5]}")
    return model.eval().requires_grad_(False)


def load_ltx(options, log):
    import torch
    from diffusers import LTX2ConditionPipeline, LTX2LatentUpsamplePipeline, LTX2Pipeline
    from diffusers.pipelines.ltx2.latent_upsampler import LTX2LatentUpsamplerModel
    started = time.perf_counter()
    model_dir = options["model_dir"]
    if options.get("transformer_nvfp4"):
        transformer = load_ltx_nvfp4(options["transformer_nvfp4"], model_dir, torch.bfloat16)
        log(f"[worker] NVFP4 transformer read in {time.perf_counter() - started:.0f} s")
        pipe = LTX2Pipeline.from_pretrained(model_dir, transformer=transformer, torch_dtype=torch.bfloat16, prompt_enhancer=None,
                                            processor=None)
    else:
        pipe = LTX2Pipeline.from_pretrained(model_dir, torch_dtype=torch.bfloat16, prompt_enhancer=None, processor=None)
    if not options.get("transformer_nvfp4") and options.get("quantize", "fp8") == "fp8":
        for name in ("transformer", "text_encoder"):
            part_started = time.perf_counter()
            fp8_by_block(getattr(pipe, name))
            log(f"[worker] {name} quantised to FP8 in {time.perf_counter() - part_started:.0f} s")
    pipe.vae.enable_tiling()  # the sharp pass decodes at 1280x704
    # the picture pipeline shares every part, and takes its own copy of the scheduler for the sound
    condition = LTX2ConditionPipeline(**pipe.components, audio_scheduler=pipe.scheduler.__class__.from_config(pipe.scheduler.config))
    upsampler = LTX2LatentUpsamplerModel.from_pretrained(model_dir, subfolder="latent_upsampler", torch_dtype=torch.bfloat16)
    upsample = LTX2LatentUpsamplePipeline(vae=pipe.vae, latent_upsampler=upsampler)
    model = {"torch": torch, "family": "ltx", "pipe": pipe, "condition": condition, "upsample": upsample,
             "rate": pipe.vocoder.config.output_sampling_rate, "active": None}
    use(model, pipe)
    log(f"[worker] LTX-2.5 loaded in {time.perf_counter() - started:.0f} s")
    return model


def use(model, pipeline):
    """Make `pipeline` the one whose parts move to the card as they run. The three LTX pipelines share their parts, and each
    pipeline's offload hooks only know its own chain, so with all three hooked a part could stay on the card (a 2 s clip
    after a sharp one peaked at 32.7 GiB). Enabling offload first moves every part back to RAM."""
    if model["active"] is pipeline:
        return pipeline
    for each in (model["pipe"], model["condition"], model["upsample"]):
        each.remove_all_hooks()
    pipeline.enable_model_cpu_offload()
    model["active"] = pipeline
    return pipeline


def load(config, log=print):
    import torch
    from diffusers import WanImageToVideoPipeline, WanPipeline
    options = config.get("options") or {}
    if options.get("family", "wan") == "ltx":
        return load_ltx(options, log)
    if options.get("family", "wan") != "wan":
        raise ValueError("family must be wan or ltx")
    started = time.perf_counter()
    pipe = WanPipeline.from_pretrained(options["model_dir"], torch_dtype=torch.bfloat16)
    first_frame = WanImageToVideoPipeline(**{k: v for k, v in pipe.components.items() if k in (
        "tokenizer", "text_encoder", "transformer", "vae", "scheduler", "transformer_2")}, expand_timesteps=True)
    if options.get("vae_tiling"):
        pipe.vae.enable_tiling()
    if options.get("offload"):
        pipe.enable_model_cpu_offload()
        first_frame.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    log(f"[worker] Wan 2.2 loaded in {time.perf_counter() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the card")
    return {"torch": torch, "family": "wan", "pipe": pipe, "first_frame": first_frame,
            "steps": int(options.get("steps") or 50), "guidance": float(options.get("guidance", 5.0))}


def render_ltx(model, inputs, on_step=None):
    """(video frames, audio, details) for one LTX-2.5 clip."""
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
    from diffusers.pipelines.ltx2.utils import DEFAULT_NEGATIVE_PROMPT, DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES
    from PIL import Image, ImageOps
    torch = model["torch"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    quality = inputs.get("quality") or "quick"
    width, height = LTX_SIZES[quality][inputs.get("shape") or "landscape"]
    frames = frames_for(inputs.get("length") or 4, LTX_FRAMES, 8, 481)  # LTX-2.5 makes up to 20 s
    generator = torch.Generator("cuda").manual_seed(seed)
    shared = {"prompt": inputs["prompt"], "negative_prompt": DEFAULT_NEGATIVE_PROMPT, "frame_rate": float(FPS),
              "num_frames": frames, "generator": generator, "return_dict": False, **LTX_UNGUIDED}
    pipe, pictures = model["pipe"], []
    # the index counts latent frames (8 video frames each), not video frames: -1 is the last
    for key, index in (("image", 0), ("last", -1)):
        path = (inputs.get(key) or [{}])[0].get("path")
        if path:
            picture = ImageOps.fit(Image.open(path).convert("RGB"), (width, height))
            pictures.append(LTX2VideoCondition(frames=picture, index=index, strength=1.0))
    if pictures:
        pipe = model["condition"]
        shared["conditions"] = pictures
    use(model, pipe)
    total = len(DISTILLED_SIGMA_VALUES) + (len(STAGE_2_DISTILLED_SIGMA_VALUES) if quality == "sharp" else 0)
    done = [0]
    if on_step:
        def step_end(pipeline, index, timestep, tensors):
            done[0] += 1
            on_step(done[0], total)
            return tensors
        shared["callback_on_step_end"] = step_end
    # no_grad, not inference_mode: the offload moves the NVFP4 transformer between RAM and the card during the call, and
    # inside inference_mode a torchao NVFP4 weight is left split (wrapper on one device, data on the other: 8.5 GiB left
    # on the card after each clip, and the next one spilled past 32 GiB)
    with torch.no_grad():
        if quality == "sharp":  # LTX's two-stage distilled recipe: half size, x2 latent upsample, a 3-step tail
            latents, audio_latents = pipe(width=width // 2, height=height // 2, sigmas=DISTILLED_SIGMA_VALUES,
                                          output_type="latent", **shared)
            latents = use(model, model["upsample"])(latents=latents, output_type="latent", return_dict=False)[0]
            # stage 2 takes the pictures again at full size (as LTX's own two-stage pipeline does), or the clip drifts from them
            full = {"width": width, "height": height} if pictures else {}  # the plain pipeline reads the size off the latents
            video, audio = use(model, pipe)(**full, sigmas=STAGE_2_DISTILLED_SIGMA_VALUES, latents=latents, audio_latents=audio_latents,
                                         noise_scale=STAGE_2_DISTILLED_SIGMA_VALUES[0], output_type="np", **shared)
        else:
            video, audio = pipe(width=width, height=height, sigmas=DISTILLED_SIGMA_VALUES, output_type="np", **shared)
    return video[0], audio[0], {"seed": seed, "quality": quality, "width": width, "height": height, "frames": frames,
                                "seconds_of_video": round(frames / FPS, 1), "first_frame": bool((inputs.get("image") or [None])[0]),
                                "last_frame": bool((inputs.get("last") or [None])[0])}


def render(model, inputs, on_step=None):
    from PIL import Image, ImageOps
    torch = model["torch"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    width, height = SIZES[inputs.get("shape") or "landscape"]
    frames = frames_for(inputs.get("length") or 2, FRAMES, 4, 121)  # Wan 2.2 is made for up to 121 frames
    steps = int(inputs.get("steps") or model["steps"])
    args = {"prompt": inputs["prompt"], "negative_prompt": (inputs.get("negative_prompt") or "").strip() or NEGATIVE,
            "width": width, "height": height, "num_frames": frames, "num_inference_steps": steps,
            "guidance_scale": model["guidance"], "generator": torch.Generator("cuda").manual_seed(seed)}
    pipe = model["pipe"]
    first = (inputs.get("image") or [{}])[0].get("path")
    if first:
        pipe = model["first_frame"]
        args["image"] = ImageOps.fit(Image.open(first).convert("RGB"), (width, height))  # fill the shape, cropping the edges
    if on_step:
        def step_end(pipeline, index, timestep, tensors):
            on_step(index + 1, steps)
            return tensors
        args["callback_on_step_end"] = step_end
    with torch.inference_mode():
        video = pipe(**args, output_type="np").frames[0]
    return video, {"seed": seed, "steps": steps, "width": width, "height": height, "frames": frames,
                   "seconds_of_video": round(frames / FPS, 1), "first_frame": bool(first)}


def generate(model, inputs, job):
    from diffusers.utils import export_to_video
    torch = model["torch"]
    job.report("Reading the description")
    started = time.perf_counter()
    report = lambda done, total: job.report(f"Filming, step {done} of {total}")
    try:
        if model["family"] == "ltx":
            video, audio, details = render_ltx(model, inputs, report)
        else:
            (video, details), audio = render(model, inputs, report), None
    except BaseException:
        torch.cuda.empty_cache()
        raise
    job.report("Writing the video")
    path = job.output(f"clip-{details['seed']}.mp4", "video/mp4")
    if audio is not None:
        from diffusers.utils import encode_video
        encode_video(video, fps=FPS, output_path=str(path), audio=audio.float().cpu(), audio_sample_rate=model["rate"])
    else:
        export_to_video(list(video), str(path), fps=FPS)
    job.detail(**details)
    print(f"[worker] clip {details['width']}x{details['height']}, {details['frames']} frames, {details.get('steps') or details.get('quality')}: "
          f"{time.perf_counter() - started:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    job.report(f"Done in {time.perf_counter() - started:.0f} s, seed {details['seed']}")


if __name__ == "__main__":
    serve(load, generate, cleanup=lambda model: model["torch"].cuda.empty_cache())
