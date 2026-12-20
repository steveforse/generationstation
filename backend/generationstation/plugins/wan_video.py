"""Wan 2.2 (TI2V 5B): short video clips from a description or a first picture."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, ModeSpec, TimingSpec
from .video import VideoInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class WanVideoPreset(WorkerPreset):
    pass


class WanVideoRuntime(WorkerRuntime):
    kind: Literal["wan_video"]
    presets: dict[str, WanVideoPreset] = Field(min_length=1)


SHAPE = InputSpec(label="Shape", kind="choice", options=("landscape", "portrait", "square"), default="landscape",
                  help="Landscape 832x480, portrait 480x832, square 640x640.")
# The Mac's lengths, in frames (4n+1, 24 per second); the rest are older names kept for jobs saved before a model with a
# `max_seconds` option took a length in whole seconds (1 to that, at most 5: Wan 2.2 is made for clips of up to 121 frames).
FRAMES = {"very short": 17, "short": 33, "2 seconds": 49, "3 seconds": 73, "5 seconds": 121}
MAC_LENGTHS = "short,very short"
LENGTH = InputSpec(label="Length", kind="choice", options=tuple(FRAMES), default="short",
                   help="Short is 1.4 seconds, very short 0.7 seconds. Longer clips need more memory than this Mac "
                        "offers.")
SECONDS = {key: round(frames / 24, 1) for key, frames in FRAMES.items()}
# The 720p shapes of Wan 2.2 TI2V, for a model whose `shapes` option is "720p" (the Windows desktop)
SHAPES_720P = "Landscape 1280x704, portrait 704x1280, square 960x960."
NEGATIVE = InputSpec(label="Avoid", kind="text", max_length=400, advanced=True,
                     help="Things to keep out of the clip. Empty uses Wan's own default list.")
SEED = InputSpec(label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
                 help="Reuse a seed to get the same clip again. Leave empty for a new one.")
PROMPT = InputSpec(
    label="Description", kind="textarea", required=True, max_length=2000,
    placeholder="A red fox trots through fresh snow in a pine forest, soft morning light, the camera follows it",
    help="Describe the subject, the motion, the setting, the light and the camera.")


class WanVideoPlugin(WorkerPlugin):
    kind = "wan_video"
    title = "Wan 2.2 video"
    description = ("Short video clips from a description or a first picture. Wan 2.2 TI2V 5B (Apache-2.0): on a Mac in 8 bits "
                   "through MLX, 832x480 clips of up to 1.4 seconds; on the Windows desktop through Diffusers, 1280x704 clips "
                   "of up to 5 seconds.")
    runtime_model = WanVideoRuntime
    worker_script = "wan_mlx_worker.py"
    max_gpus = 1
    output_kind = "video"
    make_label = "Make a clip"
    result_noun = "clip"
    # Apple silicon (MLX, 8-bit), 832x480, 33 frames, 20 steps, M5 Max (2026-11-26): about 90-100 s.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(preset="mlx", gpu=0, when={"length": "short"}, seconds=100),
        TimingSpec(preset="mlx", gpu=0, when={"length": "very short"}, seconds=60),
        # Windows (Diffusers, BF16, parts moved to the RTX 5090 as they run), 1280x704, 50 steps, 2026-11-30, timed alone:
        # 2 s 156 s, 3 s 253 s, 5 s 526 s (16.9 GiB reserved at the peak).
        TimingSpec(preset="diffusers", gpu=0, when={"length": "2"}, seconds=160),
        TimingSpec(preset="diffusers", gpu=0, when={"length": "3"}, seconds=255),
        TimingSpec(preset="diffusers", gpu=0, when={"length": "5"}, seconds=530),
    )
    modes: ClassVar[dict[str, ModeSpec]] = {
        "text": ModeSpec(label="From a description", help="Wan imagines the clip from your words.",
                         inputs={"prompt": PROMPT, "shape": SHAPE, "length": LENGTH, "negative_prompt": NEGATIVE,
                                 "seed": SEED}),
        "image": ModeSpec(
            label="From a picture", help="The picture becomes the first frame; the description says what moves.",
            inputs={"image": InputSpec(label="First frame", kind="files", accept=("image",), required=True,
                                       max_count=1, help="The clip starts from this picture. Its shape is set "
                                                         "by the Shape choice below, so use a matching picture."),
                    "prompt": PROMPT, "shape": SHAPE, "length": LENGTH, "negative_prompt": NEGATIVE, "seed": SEED}),
    }

    video: ClassVar[VideoInfo] = VideoInfo(
        guidance=("Describe the subject, the motion, the setting, the light and the camera. Clips are short (up to 1.4 seconds) and "
                  "have no sound. A first picture sets the opening frame."),
        sound="none", create="text", picture="image", seconds=SECONDS,
        roles={"text": {"prompt": "prompt", "shape": "shape", "length": "length", "negative": "negative_prompt", "seed": "seed"},
               "image": {"prompt": "prompt", "shape": "shape", "length": "length", "negative": "negative_prompt", "seed": "seed", "first": "image"}})

    def mode_inputs(self, mode, runtime=None):
        """The form with this model's own length and shapes: a length in whole seconds up to the `max_seconds` option of its
        default preset, or the Mac's two short lengths when it has none; the `shapes` option's sizes. Without a model, every
        named length."""
        inputs = super().mode_inputs(mode, runtime)
        preset = runtime.presets.get(runtime.default_preset) if runtime is not None and getattr(runtime, "presets", None) else None
        if inputs is None or preset is None:
            return inputs
        options = preset.options
        inputs = dict(inputs)
        if not options.get("max_seconds"):
            inputs["length"] = inputs["length"].model_copy(update={"options": tuple(MAC_LENGTHS.split(","))})
        else:
            top = min(int(options["max_seconds"]), 5)
            measured = ", ".join(f"{t.when['length']} s about {round(t.seconds / 60, 1):g} min" for t in self.timings
                                 if t.preset == runtime.default_preset and "length" in t.when)
            inputs["length"] = InputSpec(
                label="Length (seconds)", kind="int", minimum=1, maximum=top, default=min(2, top),
                help=f"1 to {top} seconds (Wan 2.2 is made for clips of up to 5 seconds). Longer clips take longer"
                     + (f": {measured}." if measured else "."))
        if options.get("shapes") == "720p":
            inputs["shape"] = inputs["shape"].model_copy(update={"help": SHAPES_720P})
        return inputs
