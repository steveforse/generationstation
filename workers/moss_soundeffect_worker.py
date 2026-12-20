"""MOSS-SoundEffect v2.0 worker (Apache-2.0 code and weights): sound effects and ambience from a description, 48 kHz mono, up to
30 seconds. Runs in its own environment (~/ai/envs/moss-soundeffect-v2: Python 3.12, torch 2.9.0+cu128, the
MOSS-TTS/moss_soundeffect_v2 package installed editable).

A Qwen3 text encoder, a 1.3B diffusion transformer (flow matching) and a DAC VAE. The pipeline always denoises a full 30-second latent
and crops it, so a short sound takes as long as a long one. Its denoising step is wrapped in torch.compile with CUDA graphs: the first
generation after a start compiles for a while, so load() makes a short warm-up sound before reporting ready.

Config options (from runtimes.json, per preset):
    model_dir    The downloaded OpenMOSS-Team/MOSS-SoundEffect-v2.0 folder.
    steps        Default refinement steps (100, the card's recommendation).
    sigma_shift  Flow-match shift (5.0, the card's recommendation).
    warm_up      Make a one-second sound at load so the compile happens before the first job (default true).
Inputs: prompt, length (seconds, 1-30), loop ("yes" blends the end into the start), negative (sounds to steer away from), steps,
    guidance (tenths: 40 is a CFG of 4.0), seed.
"""
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

from gs_worker import serve

MAX_SECONDS = 30.0


def loop_plan(length):
    """(seconds to generate, seconds of crossfade) for a seamless loop of `length` seconds: a little extra is made and folded back
    over the start. At the 30-second limit there is no room for extra, so the loop comes out a little shorter."""
    fade = round(min(2.0, max(0.25, length / 5)), 2)
    return min(MAX_SECONDS, length + fade), fade


def make_loop(audio, rate, fade_seconds):
    """`audio` (channels, samples) with its last `fade_seconds` crossfaded (equal power) over its start and then cut off, so the
    result plays on repeat without a seam: its end runs straight into what followed it, which is now blended into the start."""
    fade = int(round(fade_seconds * rate))
    if fade <= 0 or audio.shape[-1] <= 2 * fade:
        return audio
    body, tail = audio[..., :-fade].copy(), audio[..., -fade:]
    t = np.linspace(0.0, 1.0, fade, endpoint=False, dtype=np.float32)
    fade_in, fade_out = np.sin(t * np.pi / 2), np.cos(t * np.pi / 2)
    body[..., :fade] = body[..., :fade] * fade_in + tail * fade_out
    return body


def load(config):
    import torch
    from moss_soundeffect_v2 import MossSoundEffectPipeline

    options = config["options"]
    pipe = MossSoundEffectPipeline.from_pretrained(str(Path(options["model_dir"])), torch_dtype=torch.bfloat16, device="cuda")
    model = {"pipe": pipe, "torch": torch, "steps": int(options.get("steps", 100)), "shift": float(options.get("sigma_shift", 5.0))}
    if options.get("warm_up", True):
        started = time.perf_counter()
        pipe(prompt="Soft rain on leaves.", seconds=1.0, num_inference_steps=2, cfg_scale=4.0, sigma_shift=model["shift"], seed=1,
             progress_bar_cmd=lambda steps: steps)
        print(f"Warm-up (compile) took {time.perf_counter() - started:.0f} s, peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB reserved", flush=True)
    return model


def generate(model, inputs, job):
    torch, pipe = model["torch"], model["pipe"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    length = float(min(MAX_SECONDS, max(1, int(inputs.get("length") or 10))))
    loop = inputs.get("loop") == "yes"
    seconds, fade = loop_plan(length) if loop else (length, 0.0)
    steps = int(inputs.get("steps") or model["steps"])
    cfg = int(inputs.get("guidance") or 40) / 10
    negative = (inputs.get("negative") or "").strip()
    started = time.perf_counter()

    def progress(timesteps):
        total = len(timesteps)
        for index, step in enumerate(timesteps):
            job.report(f"Step {index + 1} of {total}")  # also where a cancel stops the job
            yield step

    job.report("Starting")
    torch.cuda.reset_peak_memory_stats()
    try:
        audio = pipe(prompt=inputs["prompt"], seconds=seconds, num_inference_steps=steps, cfg_scale=cfg, sigma_shift=model["shift"],
                     seed=seed, negative_prompt=negative, progress_bar_cmd=progress)
        job.report("Writing the sound")
        wave = audio[0].detach().float().cpu().numpy()  # (channels, samples)
        rate = pipe.sample_rate
    finally:
        torch.cuda.empty_cache()
    if loop:
        wave = make_loop(wave, rate, fade)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    if peak > 0.99:  # keep it from clipping in the file
        wave = wave * (0.99 / peak)
    import soundfile as sf

    sf.write(job.output("sound.flac", "audio/flac"), wave.T, rate, subtype="PCM_24")
    made = wave.shape[-1] / rate
    took = time.perf_counter() - started
    job.detail(seed=seed, audio_seconds=round(made, 2), steps=steps, guidance=cfg, sigma_shift=model["shift"], loop=loop,
               crossfade_seconds=fade if loop else None, negative=negative or None, sample_rate=rate,
               peak_gib=round(torch.cuda.max_memory_reserved() / 2**30, 1))
    job.report(f"Done: {made:.1f} seconds of sound in {took:.0f} s, seed {seed}")


if __name__ == "__main__":
    serve(load, generate, cleanup=lambda model: model["torch"].cuda.empty_cache())
