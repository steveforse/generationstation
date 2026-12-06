"""YuE2: makes a full song (vocals and instruments) from lyrics and a style description."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import READABLE_AUDIO, InputSpec, SettingSpec, TimingSpec
from .music import MusicInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class YuE2Preset(WorkerPreset):
    pass


class YuE2Runtime(WorkerRuntime):
    kind: Literal["yue2"]
    presets: dict[str, YuE2Preset] = Field(min_length=1)


LYRICS_HELP = ("Put each part on its own lines under a tag: [Verse], [Pre-Chorus], [Chorus], [Bridge], "
               "[Intro], [Interlude], [Outro]. Leave a blank line between parts.")


WINDOWS_SOURCE_HELP = (
    "A new version of a song: its melody and structure are read from the recording and sung again with your style and lyrics "
    "(the sound of the original is not kept). Pick one made here or add a file. Lyrics are needed: an instrumental version needs "
    "helpers that are not set up for this model. The melody planning below must not be off.")


class YuE2Plugin(WorkerPlugin):
    kind = "yue2"
    title = "YuE2"
    description = "Makes complete songs, with vocals and accompaniment, from lyrics and a description of the style."
    runtime_model = YuE2Runtime
    worker_script = "yue2_worker.py"
    max_gpus = 1
    output_kind = "audio"
    # One measurement: 49 s of audio, verse and chorus, RTX 5090 (2026-11-12).
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        # Apple silicon (MLX port, 8-bit), M5 Max: a 185 s song took 190 s, about real time.
        TimingSpec(preset="mlx", gpu=0, seconds=100, note="for a verse and chorus; about as long as the song itself"),
        TimingSpec(gpu=0, seconds=41, note="for a verse and chorus; longer lyrics take longer"),
    )
    settings: ClassVar[dict[str, SettingSpec]] = {
        "memory_budget_gib": SettingSpec(
            label="VRAM limit", target="memory_budget_gib", kind="int", minimum=12, maximum=32, unit="GiB",
            help="Most YuE2 may use on its card, including a 2 GiB cushion. Songs peak at about 11-14 GiB."),
        "quantization": SettingSpec(
            label="Precision", target="quantization", kind="choice", options=("none", "fp8"),
            option_labels={"none": "Full (BF16)", "fp8": "FP8"},
            help="fp8 uses less VRAM at some cost in quality. 'none' is full precision."),
    }
    inputs: ClassVar[dict[str, InputSpec]] = {
        "style": InputSpec(
            label="Style", kind="text", required=True, max_length=400,
            placeholder="Upbeat indie pop, female vocals, acoustic guitar, warm, summery",
            help="Describe the genre, mood, instruments and voice, separated by commas."),
        "lyrics": InputSpec(
            label="Lyrics", kind="textarea", max_length=8000,
            placeholder="[Verse]\nFirst line of the song\nSecond line\n\n[Chorus]\nThe part everyone sings",
            help=LYRICS_HELP + " Leave this empty for an instrumental (this model sings, so it often still sings something)."),
        "source": InputSpec(
            label="Start from a song", kind="files", accept=("audio",), formats=READABLE_AUDIO, max_count=1,
            help=("A new version of a song: its melody and structure are read from the recording and sung again with your style and "
                  "lyrics (the sound of the original is not kept). Pick one made here or add a file. Leave the lyrics empty for an "
                  "instrumental version, where the melody is played and not sung. The melody planning below must not be off. "
                  "Reading a 30 second song and making the new one took about 35 s.")),
        "mode": InputSpec(
            label="Melody planning", kind="choice", options=("full", "melody", "off"), default="full",
            help="'full' plans melody and chords first (best). 'off' is faster but less structured.",
            advanced=True),
        "seed": InputSpec(
            label="Seed", kind="seed", minimum=0, maximum=2**31 - 1,
            help="Leave empty for a new song each time. Reuse a seed to get the same song again.",
            advanced=True),
    }

    music: ClassVar[MusicInfo] = MusicInfo(
        guidance=("Describe the genre, mood, instruments and voice in the style box, separated by commas, and write the lyrics under "
                  "[Verse] and [Chorus] tags. The song is as long as the lyrics: more parts, a longer song. Leave the lyrics empty "
                  "for an instrumental (this model sings, so it often still sings something). It can also make a new version of a "
                  "song: the melody is read from it and sung with your style and lyrics, or played as an instrumental when the lyrics are empty."),
        create="", cover="",
        roles={"": {"style": "style", "lyrics": "lyrics", "seed": "seed", "source": "source"}})

    @staticmethod
    def _mlx(runtime) -> bool:
        return "mlx" in (runtime.worker_script or "")

    @staticmethod
    def _configured(runtime, *options) -> bool:
        return all(all(preset.options.get(name) for name in options) for preset in runtime.presets.values())

    def mode_inputs(self, mode, runtime=None):
        """Starting from a song: the Apple-silicon port has its melody reader built in; the Windows worker needs SheetSage2 set up
        (its environment and download) and, for the instrumental version, mlx-Yue's helpers (music_tools_dir)."""
        inputs = super().mode_inputs(mode, runtime)
        if runtime is None or self._mlx(runtime):
            return inputs
        if not self._configured(runtime, "sheetsage_python", "sheetsage_dir"):
            return {key: spec for key, spec in inputs.items() if key != "source"}
        if not self._configured(runtime, "music_tools_dir"):
            return {**inputs, "source": inputs["source"].model_copy(update={"help": WINDOWS_SOURCE_HELP})}
        return inputs

    def check_inputs(self, mode, values, files):
        if files.get("source") and values.get("mode") == "off":
            return ["A new version of a song follows its melody, so the melody planning cannot be off."]
        return []
