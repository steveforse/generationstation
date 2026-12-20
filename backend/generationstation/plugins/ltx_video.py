"""LTX-2.5: short video clips with sound from a description or a first picture."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, ModeSpec, TimingSpec
from .video import VideoInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class LtxVideoPreset(WorkerPreset):
    pass


class LtxVideoRuntime(WorkerRuntime):
    kind: Literal["ltx_video"]
    presets: dict[str, LtxVideoPreset] = Field(min_length=1)


SHAPE = InputSpec(label="Shape", kind="choice", options=("landscape", "portrait", "square"), default="landscape",
                  help="Landscape is wide, portrait is tall.")
QUALITY = InputSpec(label="Detail", kind="choice", options=("quick", "sharp"), default="quick",
                    option_labels={"quick": "Quick (about 700 pixels wide)", "sharp": "Sharp (about 1280 pixels wide)"},
                    help="Quick takes about half a minute for a 4 second clip. Sharp is about 5 times slower.")
# LTX-2.5 makes 1 to 20 seconds; a model's `max_seconds` option sets how long its machine goes (5 without one, the longest
# measured on a Mac).
LENGTH = InputSpec(label="Length (seconds)", kind="int", minimum=1, maximum=5, default=4,
                   help="1 to 5 seconds. Longer clips take longer. The clip comes with sound.")
SEED = InputSpec(label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
                 help="Reuse a seed to get the same clip again. Leave empty for a new one.")
PROMPT = InputSpec(
    label="Description", kind="textarea", required=True, max_length=2000,
    placeholder="A red fox trots through fresh snow in a pine forest, soft morning light, birds singing",
    help="Describe the subject, the motion, the setting, the light, the camera and what it sounds like.")


class LtxVideoPlugin(WorkerPlugin):
    kind = "ltx_video"
    title = "LTX-2.5 video"
    description = ("Short video clips with sound from a description or a first picture. LTX-2.5 (4-bit, distilled), "
                   "through MLX on a Mac and Diffusers on a desktop: up to 5 seconds at 1280x704 (longer where the model allows it). Personal use only: its licence needs a paid licence "
                   "for work above US$10M revenue.")
    runtime_model = LtxVideoRuntime
    worker_script = "ltx_mlx_worker.py"
    max_gpus = 1
    output_kind = "video"
    make_label = "Make a clip"
    result_noun = "clip"
    # Apple silicon (MLX, 4-bit distilled, 24 fps), M5 Max (2026-11-26), including the model load, one clip at a time on
    # an idle machine. Measured: quick 2 s 21 s, 4 s 32 s, 5 s 39 s; sharp 4 s 149 s. Sharp 2 s and 5 s are scaled.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(preset="mlx", gpu=0, when={"quality": "quick", "length": "2"}, seconds=21),
        TimingSpec(preset="mlx", gpu=0, when={"quality": "quick", "length": "4"}, seconds=32),
        TimingSpec(preset="mlx", gpu=0, when={"quality": "quick", "length": "5"}, seconds=39),
        TimingSpec(preset="mlx", gpu=0, when={"quality": "sharp", "length": "2"}, seconds=80),
        TimingSpec(preset="mlx", gpu=0, when={"quality": "sharp", "length": "4"}, seconds=149),
        TimingSpec(preset="mlx", gpu=0, when={"quality": "sharp", "length": "5"}, seconds=185),
        # Windows (Diffusers, Lightricks' NVFP4 distilled transformer and the BF16 text encoder, parts moved to the RTX 5090 as
        # they run), 2026-11-30, the model already loaded: quick 2 s 21 s, 4 s 32 s, 5 s 30 s; sharp 2 s 41 s, 4 s 54 s, 5 s 59 s.
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "quick", "length": "2"}, seconds=21),
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "quick", "length": "4"}, seconds=32),
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "quick", "length": "5"}, seconds=30),
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "sharp", "length": "2"}, seconds=41),
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "sharp", "length": "4"}, seconds=54),
        TimingSpec(preset="diffusers", gpu=0, when={"quality": "sharp", "length": "5"}, seconds=59),
    )
    modes: ClassVar[dict[str, ModeSpec]] = {
        "text": ModeSpec(label="From a description", help="LTX imagines the clip and its sound from your words.",
                         inputs={"prompt": PROMPT, "shape": SHAPE, "quality": QUALITY, "length": LENGTH, "seed": SEED}),
        "image": ModeSpec(
            label="From pictures", help="The picture becomes the first frame, and a last picture can end the clip; the description says what moves.",
            inputs={"image": InputSpec(label="First frame", kind="files", accept=("image",), required=True,
                                       max_count=1, help="The clip starts from this picture. Use one with the "
                                                         "shape you chose below."),
                    "last": InputSpec(label="Last frame", kind="files", accept=("image",), max_count=1,
                                      help="Optional: the clip ends on this picture, and LTX makes the motion between the two."),
                    "prompt": PROMPT, "shape": SHAPE, "quality": QUALITY, "length": LENGTH, "seed": SEED}),
    }

    video: ClassVar[VideoInfo] = VideoInfo(
        guidance=("Describe the subject, the motion, the setting, the light, the camera and what it sounds like: the clip comes with "
                  "sound. A first picture sets the opening frame, and a last picture ends the clip on it."),
        sound="automatic", create="text", picture="image",
        seconds={},
        roles={"text": {"prompt": "prompt", "shape": "shape", "quality": "quality", "length": "length", "seed": "seed"},
               "image": {"prompt": "prompt", "shape": "shape", "quality": "quality", "length": "length", "seed": "seed",
                         "first": "image", "last": "last"}})

    def mode_inputs(self, mode, runtime=None):
        """The form with the length up to the `max_seconds` option of the model's default preset (LTX-2.5 makes at most 20)."""
        inputs = super().mode_inputs(mode, runtime)
        preset = runtime.presets.get(runtime.default_preset) if runtime is not None and getattr(runtime, "presets", None) else None
        if inputs is None or preset is None or not preset.options.get("max_seconds"):
            return inputs
        top = min(int(preset.options["max_seconds"]), 20)
        return {**inputs, "length": inputs["length"].model_copy(update={
            "maximum": top, "help": f"1 to {top} seconds. Longer clips take longer and need more of the card. The clip comes with sound."})}
