"""ACE Music V1 Flash: whole songs, sung in 30 languages or instrumental, from a description and lyrics."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, TimingSpec
from .music import MusicInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime

# The languages the model was trained to sing most, as the codes its plan uses; "auto" lets the model tell from the lyrics.
LANGUAGES = ("auto", "en", "zh", "ja", "ko", "es", "pt", "fr", "de", "it", "ru", "nl", "sv", "pl", "tr", "id", "th", "vi", "hi", "uk")
KEYS = ("auto",) + tuple(f"{note} {scale}" for note in ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
                         for scale in ("major", "minor"))


class AceMusicPreset(WorkerPreset):
    pass


class AceMusicRuntime(WorkerRuntime):
    kind: Literal["ace_music"]
    presets: dict[str, AceMusicPreset] = Field(min_length=1)


class AceMusicPlugin(WorkerPlugin):
    kind = "ace_music"
    title = "ACE Music"
    description = ("Makes complete songs, sung in 30 languages or instrumental, from a description and lyrics. "
                   "ACE Music V1 Flash: a language model plans the song and writes it, a diffusion model renders 48 kHz stereo.")
    runtime_model = AceMusicRuntime
    worker_script = "ace_music_worker.py"
    max_gpus = 1
    output_kind = "audio"
    # RTX 5090, vLLM BF16 language model, 2026-12-15: 6 s for 30 s of music, 12 s for 60, 23 s for 120, 57 s for 300.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(preset="cuda", gpu=0, when={"length": "30"}, seconds=6),
        TimingSpec(preset="cuda", gpu=0, when={"length": "60"}, seconds=12),
        TimingSpec(preset="cuda", gpu=0, when={"length": "120"}, seconds=23),
        TimingSpec(preset="cuda", gpu=0, when={"length": "180"}, seconds=35),
        TimingSpec(preset="cuda", gpu=0, when={"length": "240"}, seconds=46),
        TimingSpec(preset="cuda", gpu=0, when={"length": "300"}, seconds=57),
    )
    inputs: ClassVar[dict[str, InputSpec]] = {
        "style": InputSpec(
            label="Description", kind="text", required=True, max_length=1500,
            placeholder="Warm acoustic pop, soft female vocal, fingerpicked guitar, builds to a full final chorus",
            help="What a listener would hear: the genre, voice, instruments, mood and the sound of the mix. "
                 "Say \"instrumental\" for a piece without singing."),
        "lyrics": InputSpec(
            label="Lyrics", kind="textarea", max_length=2500,
            placeholder="[Verse]\nMorning light across the quiet street\n\n[Chorus]\nSing it out loud, we're moving on",
            help="Put each part under a tag: [Verse], [Chorus], [Bridge], [Outro]. Leave this empty for an instrumental. "
                 "Description and lyrics together can be at most 4,000 characters."),
        "length": InputSpec(label="Length (seconds)", kind="int", minimum=10, maximum=600, default=120,
                            help="The most seconds of music to make, 10 to 600 (ACE Music's limit, 10 minutes)."),
        "language": InputSpec(label="Language", kind="choice", options=LANGUAGES, default="auto", advanced=True,
                              help="The language the lyrics are sung in. Auto tells it from the lyrics."),
        "tempo": InputSpec(label="Tempo (BPM)", kind="int", minimum=30, maximum=300, placeholder="auto", advanced=True,
                           help="Beats per minute. Leave empty and the model picks one to suit the description."),
        "key": InputSpec(label="Key", kind="choice", options=KEYS, default="auto", advanced=True,
                         help="The musical key. Auto lets the model choose."),
        "time_signature": InputSpec(label="Time signature", kind="choice", options=("auto", "2/4", "3/4", "4/4", "6/8"), default="auto",
                                    advanced=True, help="Beats per bar. Auto lets the model choose."),
        "seed": InputSpec(label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
                          help="Reuse a seed to get the same song again. Leave empty for a new one."),
    }

    music: ClassVar[MusicInfo] = MusicInfo(
        guidance=("Describe what a listener would hear: genre, voice, instruments, mood and production, in a sentence or two or as "
                  "comma-separated tags; describe the sound rather than naming an artist. Write the lyrics under [Verse] and "
                  "[Chorus] tags, in the language to be sung (empty for an instrumental). The length is a maximum."),
        create="", roles={"": {"style": "style", "lyrics": "lyrics", "length": "length", "language": "language", "tempo": "tempo",
                               "key": "key", "time_signature": "time_signature", "seed": "seed"}})
