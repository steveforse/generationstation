"""Breeze TTS 2 (BreezeBlue): English and Chinese speech in a described or cloned voice."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import READABLE_AUDIO, InputSpec, ModeSpec, TimingSpec
from .speech import Cues, Direction, SpeechInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class BreezeTTSPreset(WorkerPreset):
    pass


class BreezeTTSRuntime(WorkerRuntime):
    kind: Literal["breeze_tts"]
    presets: dict[str, BreezeTTSPreset] = Field(min_length=1)


SEED = InputSpec(label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
                 help="Reuse a seed to get the same take again. Leave empty for a fresh one.")
TEXT = InputSpec(
    label="What to say", kind="textarea", required=True, max_length=3000,
    placeholder="Good evening, and welcome aboard. (laugh) Mind the gap!",
    help="Put a sound in round brackets where it should happen: (laugh), (sigh), (cough), (clears throat). "
         "These are the ones the model's card shows; others may work.")


class BreezeTTSPlugin(WorkerPlugin):
    kind = "breeze_tts"
    title = "Breeze TTS 2"
    description = ("English and Chinese speech in a voice described in words or cloned from a short sample. "
                   "BreezeBlue's licence allows research and personal use only, not a company's own work.")
    runtime_model = BreezeTTSRuntime
    worker_script = "breeze_tts_mlx_worker.py"
    max_gpus = 1
    output_kind = "audio"
    make_label = "Make speech"
    result_noun = "recording"
    # Apple silicon (MLX, 8-bit), 2026-11-26: 2 s of speech in about 10 s on a warm start while other jobs ran.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(preset="mlx", gpu=0, seconds=8, note="for a sentence or two"),
        # Windows (BreezeBlue's server in WSL, BF16, eager), 2026-11-30: 5.3 s of speech in 9.6 s on the RTX 4080; a clone
        # with its sample written down first, 3.8 s in 6.1 s.
        TimingSpec(preset="eager", gpu=1, seconds=10, note="for a sentence or two"),
        # Windows, fast (--fast-all) on the RTX 5090, 2026-11-30: 5.3 s of speech in 1.8-2.1 s, 25.8 s in 8.6 s; a clone with
        # its sample written down first (Whisper base on the processor), 5.7 s in 4.0 s.
        TimingSpec(preset="fast", gpu=0, seconds=2, note="for a sentence or two"),
    )
    speech: ClassVar[SpeechInfo] = SpeechInfo(
        voices={"design": "design", "clone": "clone"},
        direction=Direction(
            text=("Describe the voice and its manner in plain words: 'a warm middle-aged woman, calm and clear', or "
                  "'quietly, with a smile' (the Direction field, when you clone). It can also put a sound in the text, in round "
                  "brackets. The model's card shows four; others may work."),
            examples=["quietly, with a smile", "calm and clear", "tired and slow"],
            style_fields={"design": "voice", "clone": "voice"},
            cues=Cues(open="(", close=")", kind="sounds", open_vocabulary=True,
                      examples=["(laugh)", "(sigh)", "(cough)", "(clears throat)"],
                      text="Put a sound in round brackets where it should happen. The model's card shows these four; others may work.")),
        roles={
            "design": {"text": "prompt", "seed": "seed", "voice_description": "voice"},
            "clone": {"text": "prompt", "seed": "seed", "direction": "voice", "sample": "sample", "sample_text": "sample_text"},
        })
    modes: ClassVar[dict[str, ModeSpec]] = {
        "design": ModeSpec(
            label="Describe a voice",
            help="Describe who is speaking and how, and the model invents a voice to match.",
            inputs={
                "prompt": TEXT,
                "voice": InputSpec(
                    label="Voice", kind="text", required=True, max_length=300,
                    placeholder="A warm middle-aged woman, calm and clear",
                    help="Age, gender, tone and manner in plain words."),
                "seed": SEED,
            }),
        "clone": ModeSpec(
            label="Clone a voice",
            help="Speak the text in the voice of a short sample. Only clone voices you have permission to use.",
            inputs={
                "prompt": TEXT,
                "sample": InputSpec(
                    label="Voice sample", kind="files", accept=("audio",), formats=READABLE_AUDIO, required=True, max_count=1,
                    help="5-15 seconds of one person speaking clearly, without music."),
                "sample_text": InputSpec(
                    label="What the sample says", kind="text", max_length=1000,
                    help="The exact words in the sample. Left empty, they are written down for you."),
                "voice": InputSpec(
                    label="Direction", kind="text", max_length=300, advanced=True,
                    help="Optional: how to say it, for example \"quietly, with a smile\"."),
                "seed": SEED,
            }),
    }
