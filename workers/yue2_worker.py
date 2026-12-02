"""YuE2 song worker. Runs in its own environment with the official `yue2_infer` package.

Config options (from runtimes.json): model_dir, vae_dir, and for a new version of a song sheetsage_python and sheetsage_dir (the
SheetSage2 environment and download) and music_tools_dir (for its instrumental version). Start settings: memory_budget_gib,
quantization.
Inputs: style, lyrics, mode ("full", "melody", "off"), seed, cfg_scale, and optionally source (a song: [{"path"}]). With a source the
song is a new version of it: workers/sheetsage2_transcribe.py reads its melody (and with "full" its chords) as ABC notation in its
own environment, and YuE2 sings that score with the new style and lyrics. With a source and no lyrics the new version is an
instrumental, as on the Mac: the melody is moved to the instrument voice by mlx-Yue's helpers (`lyra.music_tools.instrumentalize`
and `instrumental`, pure Python, installed in music_tools_dir; see docs/development.md).
"""
import json
import random
import subprocess
import time
from pathlib import Path

from gs_worker import serve

# Blank lyrics do not make an instrumental (the model then invents words and sings them). Sections that name no singing do.
INSTRUMENTAL = "[Intro: Instrumental]\n\n[Instrumental Break]\n\n[Outro: Instrumental]"

def _flash_attention_works():
    """Windows PyTorch wheels ship the FlashAttention op without its kernels; try it once."""
    import warnings

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    try:
        q = torch.zeros(1, 1, 1, 64, device="cuda", dtype=torch.bfloat16)
        with warnings.catch_warnings(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            warnings.simplefilter("ignore")
            torch.nn.functional.scaled_dot_product_attention(q, q, q)
        return True
    except RuntimeError:
        return False


def _use_cudnn_attention_when_flash_is_missing(log=print):
    """YuE2 picks FlashAttention when the op exists, even if this build cannot run it.

    Its cuDNN attention path is a supported alternative; make it the choice for "auto".
    """
    if _flash_attention_works():
        return
    from yue2 import cuda_graph

    original = cuda_graph.GraphAR.__init__
    if getattr(original, "_gs_patched", False):
        return

    def init(self, *args, attention_backend="auto", **kwargs):
        original(self, *args, attention_backend="cudnn" if attention_backend == "auto" else attention_backend,
                 **kwargs)

    init._gs_patched = True
    cuda_graph.GraphAR.__init__ = init
    log("[worker] FlashAttention is not in this PyTorch build; using cuDNN attention")


def load(config):
    from yue2 import YuE2Pipeline

    _use_cudnn_attention_when_flash_is_missing()

    options, settings = config["options"], config["settings"]
    pipe = YuE2Pipeline(options["model_dir"], options["vae_dir"], device="cuda",
                        memory_budget_gib=settings.get("memory_budget_gib", 24),
                        quantization=settings.get("quantization", "none"), progress=False)
    # Load the weights now, so "loaded" means ready to sing rather than loading on the first song.
    pipe._load_model()
    pipe.gs_sheetsage = (options.get("sheetsage_python"), options.get("sheetsage_dir"))
    pipe.gs_music_tools = options.get("music_tools_dir")
    return pipe


def instrumental_style(style):
    """The style asking for no singing, in the words mlx-Yue's own `--instrumental` uses (as workers/yue2_mlx_worker.py)."""
    if "instrumental" not in style.lower():
        style = "Instrumental, " + style.lstrip("., ")
    for cue in ("no vocals", "no singing"):
        if cue not in style.lower():
            style = style.rstrip("., ") + f", {cue}"
    return style.rstrip("., ") + "."


def instrumentalize(score, music_tools):
    """(score, lyric tags) for an instrumental version: the vocal melody moves to the instrument voice."""
    import sys

    if music_tools and music_tools not in sys.path:
        sys.path.insert(0, music_tools)
    try:
        from lyra.music_tools.instrumental import lyric_tags
        from lyra.music_tools.instrumentalize import convert_score
    except ImportError as error:
        raise RuntimeError("An instrumental version needs mlx-Yue's instrumental helpers, which are not installed (see docs/development.md).") from error
    converted, _report = convert_score(score, overlap="vocal", keep_chords=True)
    return converted, lyric_tags(converted)


def read_score(sheetsage, source, planning, job):
    """The melody (with "full", also the chords) of a recording as ABC notation, read by SheetSage2 in its own environment."""
    python, model_dir = sheetsage
    if not (python and model_dir):
        raise RuntimeError("Starting from a song needs SheetSage2, which is not set up for this model (see docs/development.md).")
    job.report("Reading the melody of the song")
    job.dir.mkdir(parents=True, exist_ok=True)
    output = job.dir / "source-score.abc"
    script = Path(__file__).resolve().parent / "sheetsage2_transcribe.py"
    argv = [python, str(script), model_dir, source, str(output)] + (["--full"] if planning == "full" else [])
    process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace")
    try:
        while process.poll() is None:
            if job.cancel_requested:
                process.kill()
                raise InterruptedError("cancelled")
            time.sleep(0.5)
        out, err = process.communicate()
    finally:
        if process.poll() is None:
            process.kill()
    lines = [line for line in out.splitlines() if line.startswith("{")]
    answer = json.loads(lines[-1]) if lines else {"error": (err.strip().splitlines() or ["it stopped without an answer"])[-1]}
    if "error" in answer or not output.exists():
        raise RuntimeError(f"The melody of that song could not be read: {answer.get('error')}")
    print(f"[worker] SheetSage2: {answer}", flush=True)
    try:
        return output.read_text(encoding="utf-8")
    finally:
        output.unlink(missing_ok=True)


def generate(pipe, inputs, job):
    from yue2.protocol import SongRequest

    seed = inputs.get("seed")
    planning = inputs.get("mode") or "full"
    lyrics, style = (inputs.get("lyrics") or "").strip(), inputs["style"]
    source = (inputs.get("source") or [{}])[0].get("path")
    instrumental = bool(source) and not lyrics
    score = None
    if source:
        planning = "melody" if instrumental else planning  # the instrumental conversion works on the melody score
        score = read_score(pipe.gs_sheetsage, source, planning, job)
        if instrumental:
            score, lyrics = instrumentalize(score, pipe.gs_music_tools)
            style = instrumental_style(style)
    request = SongRequest(style=style, lyrics=lyrics or INSTRUMENTAL, cot=planning,
                          seed=seed if isinstance(seed, int) else random.randrange(1, 2**31),
                          cfg_scale=inputs.get("cfg_scale"), abc=score, id="song")
    job.report("Writing the melody")
    plan = pipe.plan(request=request)
    job.report("Composing the song")
    semantic = pipe.generate_semantic(plan)
    job.report("Rendering the instruments and voice")
    latents = pipe.synthesize(semantic)
    job.report("Mixing the audio")
    audio = pipe.decode(latents)

    import soundfile as sf
    sf.write(job.output("song.flac", "audio/flac"), audio, 48000, subtype="PCM_24")
    if plan.abc:
        job.output("melody.abc", "text/plain").write_text(plan.abc, encoding="utf-8")
    job.detail(seed=request.seed, mode=request.cot, audio_seconds=round(len(audio) / 48000, 1), **({"from_song": True, "instrumental": instrumental} if source else {}))
    job.report(f"Done: {len(audio) / 48000:.0f} seconds, seed {request.seed}")


if __name__ == "__main__":
    serve(load, generate)
