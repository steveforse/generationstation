"""Unlimited-SVG (Baidu): a picture redrawn as an editable SVG drawing."""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, TimingSpec
from .images import ImageInfo
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class UnlimitedSVGPreset(WorkerPreset):
    pass


class UnlimitedSVGRuntime(WorkerRuntime):
    kind: Literal["unlimited_svg"]
    presets: dict[str, UnlimitedSVGPreset] = Field(min_length=1)


LOOSENESS = InputSpec(
    label="Looseness", kind="int", minimum=0, maximum=100, slider=True, step=5, scale=100, advanced=True,
    help="How freely the model draws (its sampling temperature). 0 traces exactly and always gives the same drawing; keep it "
         "low, up to 0.30, for diagrams, charts and text. Photos do better at 0.50-0.80, which avoids repeated shapes.")


class UnlimitedSVGPlugin(WorkerPlugin):
    kind = "unlimited_svg"
    title = "Unlimited-SVG"
    description = ("Redraws a picture as an SVG: shapes, colours and text you can edit in a vector program and scale to any size. "
                   "Best on drawings, logos, diagrams and charts; photos come back as flat vector art.")
    runtime_model = UnlimitedSVGRuntime
    worker_script = "unlimited_svg_linux_worker.py"
    max_gpus = 1
    output_kind = "image"
    make_label = "Make SVG"
    result_noun = "drawing"
    # Windows, vLLM 0.33 in WSL, 2026-12-01: a simple diagram (340 tokens) in 0.8 s on the RTX 5090 and 1.2 s on the RTX 4080; a
    # photo (9,400-11,100 tokens) in 30 s on the 5090 (317 tok/s) and 55 s on the 4080 (202 tok/s).
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(when={"style": "photo"}, gpu=0, seconds=30, note="for a photo; a simple drawing takes a second or two"),
        TimingSpec(when={"style": "photo"}, gpu=1, seconds=55, note="for a photo; a simple drawing takes a second or two"),
        TimingSpec(gpu=0, seconds=1, note="for a simple diagram; a detailed drawing takes longer"),
        TimingSpec(gpu=1, seconds=1.2, note="for a simple diagram; a detailed drawing takes longer"),
    )
    # On the Images page beside the picture models; it starts from a picture, so the chat's make_image tool leaves it out.
    image: ClassVar[ImageInfo] = ImageInfo(
        guidance=("Add the picture to redraw as an SVG, and say whether it is a drawing (traced exactly, text kept as text) or a "
                  "photo (redrawn as flat vector art). Download the .svg to edit it in a vector program."),
        create="", roles={"": {"pictures": "picture", "seed": "seed"}}, traces=True)
    inputs: ClassVar[dict[str, InputSpec]] = {
        "picture": InputSpec(
            label="Picture", kind="files", accept=("image",), required=True, max_count=1,
            help="The picture to redraw: PNG, JPEG or WebP. It is read at up to 2048 pixels on its long side."),
        "style": InputSpec(
            label="Kind of picture", kind="choice", options=("drawing", "photo"), default="drawing",
            option_labels={"drawing": "Drawing, logo, diagram or chart", "photo": "Photo or painting"},
            help="Drawings are traced exactly, keeping lines and text precise. Photos are redrawn more loosely, which avoids "
                 "repeated shapes; expect flat vector art rather than a photo."),
        # The card's advice, as defaults that follow the kind of picture: 0-0.3 for exact detail, 0.5-0.8 for photos.
        "looseness": LOOSENESS.model_copy(update={"default": 0, "show_when": {"style": "drawing"}}),
        "photo_looseness": LOOSENESS.model_copy(update={"default": 60, "show_when": {"style": "photo"}}),
        "max_tokens": InputSpec(
            label="Length limit (tokens)", kind="int", minimum=2000, maximum=30000, default=30000, slider=True, step=1000,
            advanced=True,
            help="The most SVG the model may write. A detailed picture needs more: a photo took 8,000-10,000 tokens, about 35 s. "
                 "A drawing cut off at the limit is incomplete, so the job fails instead of giving a simpler one."),
        "seed": InputSpec(
            label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
            help="Reuse a seed to get the same drawing again. At looseness 0 every run is the same anyway."),
    }
