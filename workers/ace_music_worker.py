"""ACE Music V1 Flash worker: whole songs, sung in 30 languages or instrumental, from a description and lyrics; 48 kHz stereo.
Runs in the environment of ACE Music's own code checkout (~/ai/ace-music, tag v0.2.2: `uv sync --extra pytorch --extra vllm`;
the code is Apache-2.0, the weights are under the ACE Music v1 Flash Community License).

A looped Qwen3.5 2B language model writes a plan (tempo, key, metre, length, language), then the music tokens; a diffusion
transformer and an audio decoder render them in windows while the tokens arrive. ACE's own Pipeline keeps three model processes
resident (the language model on vLLM, the DiT and the decoder on PyTorch); this worker starts it once and runs one song per job.

Config options (from runtimes.json, per preset):
    repo_dir        The ACE Music code checkout (put on sys.path).
    models_dir      The downloaded ACE-Music/ACE-Music-V1-Flash folder (lm/, drafter/, dit/, decoder/, lm-int8/, ...).
    lm_dir          The language-model folder to load (default models_dir/lm, BF16).
    drafter         true: let vLLM draft with the released DSpark drafter (default false, as ACE's own default).
    gpu_memory_utilization, kv_cache_memory_bytes   vLLM's share of the card and its cache (ACE sizes them from the card if absent).
Inputs: style (the description), lyrics (empty makes an instrumental), length (seconds, a maximum), language, tempo, key,
    time_signature, seed.
"""
import argparse
import os
import shutil
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from gs_worker import JobCancelled, serve

RATE = 48000
BEATS = {"2/4": 2, "3/4": 3, "4/4": 4, "6/8": 6}


def ace_key(key):
    """'Bb major' as ACE's plan spells it: 'B♭ major'."""
    note, _, scale = key.partition(" ")
    if len(note) == 2 and note[1] == "b":
        note = note[0] + "♭"
    return f"{note} {scale}".strip()


def load(config):
    options = config["options"]
    sys.path.insert(0, str(Path(options["repo_dir"])))
    from acemusic.backend import add_model_arguments, worker_commands
    from acemusic.pipeline import Pipeline

    models = Path(options["models_dir"])
    argv = ["--models", str(models), "--backend", "pytorch", "--lm-backend", "vllm",
            "--target", str(options.get("lm_dir") or models / "lm")]
    if options.get("drafter"):
        argv += ["--drafter", str(models / "drafter")]
    if options.get("gpu_memory_utilization") is not None:
        argv += ["--gpu-memory-utilization", str(options["gpu_memory_utilization"])]
    if options.get("kv_cache_memory_bytes") is not None:
        argv += ["--kv-cache-memory-bytes", str(int(options["kv_cache_memory_bytes"]))]
    parser = argparse.ArgumentParser()
    add_model_arguments(parser)
    args = parser.parse_args(argv)
    work = Path(config["output_dir"]) / ".ace-music"
    sessions = work / "sessions"
    shutil.rmtree(sessions, ignore_errors=True)  # computation files of songs an earlier run left behind
    sessions.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    pipeline = Pipeline(worker_commands(args), work / "logs", quiet=True)
    try:
        # The model processes load in the background; wait for them, then make the short private song ACE's own service makes at
        # start (acemusic/engine.py), so the first real song is not slowed by compiling and the start fails here if a model does.
        for worker in dict.fromkeys(pipeline.workers.values()):
            worker.wait_ready()
        print(f"[worker] ACE Music models loaded in {time.perf_counter() - started:.0f} s; warming up", flush=True)
        warm_up(pipeline, work)
    except BaseException:
        pipeline.close()
        raise
    print(f"[worker] ACE Music ready in {time.perf_counter() - started:.0f} s", flush=True)
    return {"pipeline": pipeline, "sessions": sessions}


def warm_up(pipeline, work):
    import json
    from tempfile import TemporaryDirectory

    import acemusic
    from acemusic.options import validate_options
    from acemusic.session import Session
    from acemusic.timeline import FRAME_RATE, HOP, WINDOW_FRAMES

    preset = json.loads((Path(acemusic.__file__).parent / "data" / "warmup.json").read_text(encoding="utf-8"))
    options = validate_options(dict(preset, abc=False, music=True, seed=831001, duration=(WINDOW_FRAMES + HOP) / FRAME_RATE,
                                    fixed_window=True))
    pipeline.warmup = True
    try:
        with TemporaryDirectory(prefix="warmup-", dir=work) as folder:
            song = Session(Path(folder), options)
            pipeline.run(song)
            if song.status != "complete":
                raise RuntimeError(f"ACE Music's warm-up song ended as {song.status}")
    finally:
        pipeline.warmup = False


def song_options(inputs):
    from acemusic.options import validate_options

    values = {"caption": inputs["style"], "lyrics": inputs.get("lyrics") or "", "seed": inputs.get("seed"),
              "duration": float(inputs.get("length") or 120), "abc": False, "music": True, "cfg_scale": 1,
              "fixed_window": True, "streaming": True}
    if inputs.get("tempo"):
        values["bpm"] = float(inputs["tempo"])
    if inputs.get("key") not in (None, "", "auto"):
        values["keyscale"] = ace_key(inputs["key"])
    if inputs.get("time_signature") in BEATS:
        values["timesignature"] = BEATS[inputs["time_signature"]]
    if inputs.get("language") not in (None, "", "auto"):
        values["language"] = inputs["language"]
    return validate_options(values)


def generate(model, inputs, job):
    import soundfile as sf
    from acemusic.audio_output import committed_pcm, processed_range, track_gain
    from acemusic.session import Session

    options = song_options(inputs)
    session = Session(model["sessions"], options)
    outcome = {}

    def run():
        try:
            model["pipeline"].run(session)
        except BaseException as exc:  # noqa: BLE001 - handed to the job below
            outcome["error"] = exc

    started = time.perf_counter()
    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        try:
            job.report("Planning the song")
            while thread.is_alive():
                thread.join(1.0)
                if job.cancel_requested:
                    raise JobCancelled()
                made = session.pcm.stat().st_size / (8 * RATE) if session.pcm.exists() else 0
                if made >= 1:
                    job.report(f"Writing the song: {made:.0f} s of music so far")
        except JobCancelled:
            session.request_cancel()  # the audio loop stops at once, the language model at its next step
            thread.join(60)
            raise
        if "error" in outcome:
            raise outcome["error"]
        if session.status != "complete":
            error = next((event.get("message") for event in reversed(session.events) if event.get("event") == "error"), "")
            raise RuntimeError(f"The song ended as {session.status}{': ' + error if error else ''}")
        audio = committed_pcm(session.pcm)
        if not len(audio):
            raise RuntimeError("The model produced no audio.")
        job.report("Saving")
        # The same level ACE's own player and WAV files use: its track gain, applied with its limiter.
        gain = track_gain(audio)
        sf.write(job.output("song.flac", "audio/flac"), processed_range(audio, 0, len(audio), gain), RATE, subtype="PCM_24")
        plan = (session.state or {}).get("metadata") or {}
        seconds = len(audio) / RATE
        job.detail(seed=options["seed"], audio_seconds=round(seconds, 1), instrumental=not (inputs.get("lyrics") or "").strip(),
                   tempo=plan.get("bpm"), key=plan.get("keyscale"), language=plan.get("language"))
        job.report(f"Done: {seconds:.0f} seconds of music in {time.perf_counter() - started:.0f} s, seed {options['seed']}")
    finally:
        if not thread.is_alive():
            shutil.rmtree(session.directory, ignore_errors=True)


if __name__ == "__main__":
    serve(load, generate)
