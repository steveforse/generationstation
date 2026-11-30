"""MiniMax Music 3 song worker for the Windows desktop, through Diffusers' modular pipeline (CUDA). Runs in the Qwen Image worker's
environment (Diffusers 0.43 has MiniMaxMusic3ModularPipeline). Same inputs and files as the Mac worker
(workers/minimax_music_mlx_worker.py). MiniMax-Music3 Community License: free to use, but a commercial product must display
"MiniMax-Music3" on its interface, and the revenue such products and services generate above US$20 million a year needs MiniMax's
written authorisation.

A Qwen3 language model writes the song's semantic codes frame by frame, a flow-matching transformer turns them into latents and a
vocoder makes 44.1 kHz stereo. Loaded once and kept on the card.

Config options (from runtimes.json, per preset):
    model_dir   the MiniMaxAI/MiniMax-Music3 folder
    offload     true: keep the parts in system RAM and move each to the card as it runs
Inputs: style (the caption), lyrics (empty makes an instrumental), length (seconds, a maximum), steps (1 to 30), seed.
"""
import random
import time

from gs_worker import JobCancelled, serve


def load(config, log=print):
    import torch
    from diffusers import ModularPipeline
    options = config.get("options") or {}
    started = time.perf_counter()
    pipe = ModularPipeline.from_pretrained(options["model_dir"])
    pipe.load_components(torch_dtype=torch.bfloat16)
    if options.get("offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    log(f"[worker] MiniMax Music 3 ready in {time.perf_counter() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB on the card")
    return {"pipe": pipe, "torch": torch}


def compose(model, inputs, job, seed):
    torch = model["torch"]
    if job.cancel_requested:
        raise JobCancelled()
    # The model refuses an empty lyric; it wants the marker spelled out for a piece without singing.
    lyrics = (inputs.get("lyrics") or "").strip() or "[instrumental]"
    job.report("Composing the song")
    with torch.inference_mode():
        audio = model["pipe"](prompt=inputs["style"], lyrics=lyrics, audio_duration=float(inputs.get("length") or 60),
                              num_inference_steps=int(inputs.get("steps") or 30), generator=torch.Generator("cuda").manual_seed(seed),
                              output_type="np", output="audios")
    if job.cancel_requested:
        raise JobCancelled()
    audio = audio[0]  # (channels, samples)
    return audio.T, 44100


def generate(model, inputs, job):
    import soundfile as sf
    torch = model["torch"]
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    started = time.perf_counter()
    try:
        audio, rate = compose(model, inputs, job, seed)
    finally:
        torch.cuda.empty_cache()
    if audio.size == 0:
        raise RuntimeError("The model produced no audio.")
    job.report("Saving")
    sf.write(job.output("song.flac", "audio/flac"), audio, rate, subtype="PCM_24")
    seconds = len(audio) / rate
    peak = round(torch.cuda.max_memory_reserved() / 2**30, 1)
    torch.cuda.reset_peak_memory_stats()
    job.detail(seed=seed, audio_seconds=round(seconds, 1), instrumental=not (inputs.get("lyrics") or "").strip(),
               steps=int(inputs.get("steps") or 30), peak_gib=peak)
    job.report(f"Done: {seconds:.0f} seconds of music in {time.perf_counter() - started:.0f} s, seed {seed}")


if __name__ == "__main__":
    serve(load, generate)
