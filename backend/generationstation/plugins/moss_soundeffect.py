"""MOSS-SoundEffect v2.0: sound effects and ambience (waves, birdsong, rain, a waterfall, footsteps) from a description."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, TimingSpec
from .sound import SoundInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class MossSoundEffectPreset(WorkerPreset):
    pass


class MossSoundEffectRuntime(WorkerRuntime):
    kind: Literal["moss_soundeffect"]
    presets: dict[str, MossSoundEffectPreset] = Field(min_length=1)


class MossSoundEffectPlugin(WorkerPlugin):
    kind = "moss_soundeffect"
    title = "MOSS-SoundEffect"
    description = ("Makes sound effects and ambience from a description: waves, birdsong, rain, a waterfall, a busy street, footsteps. "
                   "MOSS-SoundEffect v2.0 (Apache-2.0), up to 30 seconds at 48 kHz, optionally as a seamless loop.")
    runtime_model = MossSoundEffectRuntime
    worker_script = "moss_soundeffect_worker.py"
    max_gpus = 1
    output_kind = "audio"
    make_label = "Make a sound"
    result_noun = "sound"
    # RTX 5090, 2026-12-13, through the app: 6.4 s for 10, 20 and 30 s alike (the model always denoises 30 s and crops); the compile
    # happens during the start (71 s), so the first sound is as quick as the rest.
    timings: ClassVar[tuple[TimingSpec, ...]] = (TimingSpec(preset="cuda", gpu=0, seconds=7),)
    inputs: ClassVar[dict[str, InputSpec]] = {
        "prompt": InputSpec(
            label="Sound", kind="textarea", required=True, max_length=1000,
            placeholder="Gentle waves rolling onto a sandy beach, seagulls calling in the distance, light wind, field recording",
            help="What can be heard, near and far, in a sentence or two. English or Chinese."),
        "length": InputSpec(label="Length (seconds)", kind="int", minimum=1, maximum=30, default=10,
                            help="Seconds of sound, up to 30."),
        "loop": InputSpec(label="Seamless loop", kind="choice", options=("no", "yes"), default="no",
                          option_labels={"no": "No", "yes": "Yes: the end flows back into the start"},
                          help="For ambience to play on repeat: the end is blended into the start so the sound loops without a seam."),
        "negative": InputSpec(label="Leave out", kind="text", max_length=300, placeholder="music, speech, clicks", advanced=True,
                              help="Sounds to steer away from, separated by commas."),
        "steps": InputSpec(label="Steps", kind="int", minimum=10, maximum=200, placeholder="100", advanced=True,
                           help="How many refinement steps (100 if empty). Fewer is faster and rougher."),
        "guidance": InputSpec(label="Follow the description", kind="int", minimum=10, maximum=100, default=40, advanced=True,
                              slider=True, step=5, scale=10,
                              help="How strictly the sound follows the description (4.0 is the model's own). Higher can sound harsher."),
        "seed": InputSpec(label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
                          help="Reuse a seed to get the same sound again. Leave empty for a new one."),
    }

    sound: ClassVar[SoundInfo] = SoundInfo(
        guidance=("Describe what can be heard and how far away, in a sentence: \"a babbling brook over stones, birds in the trees "
                  "nearby, a woodpecker far off\". Words such as \"field recording\" and \"no music\" keep it natural. "
                  "Turn on Seamless loop for ambience to play on repeat."),
        create="", roles={"": {"prompt": "prompt", "length": "length", "loop": "loop", "negative": "negative", "steps": "steps", "guidance": "guidance", "seed": "seed"}})
