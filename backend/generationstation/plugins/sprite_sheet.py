"""Sprite sheet: a workflow that turns a character description into eight walking directions of pixel art.

The worker (workers/sprite_sheet_worker.py) asks the host for a picture model that draws pixel art (PictureModelBroker in
picture_models.py starts Krea 2 through the normal capacity checks when it is not running, and stops it again afterwards if it
started it), has it draw a five-view turnaround and makes the eight directions from it (workers/sprite_sheet.py).
"""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, TimingSpec
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime


class SpriteSheetRuntime(WorkerRuntime):
    kind: Literal["sprite_sheet"]
    presets: dict[str, WorkerPreset] = Field(min_length=1)


class SpriteSheetPlugin(WorkerPlugin):
    kind = "sprite_sheet"
    title = "Sprite sheet"
    description = "Draws a character as pixel art in eight walking directions, on a transparent sheet ready for a game."
    runtime_model = SpriteSheetRuntime
    worker_script = "sprite_sheet_worker.py"
    max_gpus = 1
    output_kind = "image"
    make_label = "Make the sprites"
    result_noun = "sprite sheet"
    picture_model_jobs = True  # its jobs ask the host for a pixel-art picture model (PictureModelBroker)
    # 2026-12-06, Krea 2 Turbo already running on the RTX 5090: about 10 s for the picture and under a second for the sheet.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(when={}, seconds=12, note="with Krea 2 running; starting it first adds about 10-60 s"),
    )
    inputs: ClassVar[dict[str, InputSpec]] = {
        # Named "prompt", as a picture's description is, so results are titled by it.
        "prompt": InputSpec(
            label="Character", kind="textarea", required=True, max_length=1500,
            placeholder="A tall ancient Egyptian mummy wrapped in thick horizontal bands of worn linen bandage, loose trailing "
                        "strips, faint glowing green eyes",
            help="Who or what to draw: build, clothing, colours, anything they carry. Say nothing about angles or the sheet; "
                 "the workflow asks for the views itself."),
        "body": InputSpec(
            label="Proportions", kind="choice", options=("realistic", "stylised"), default="realistic",
            option_labels={"realistic": "Realistic (about 7.5 heads tall)", "stylised": "Stylised (a larger head)"},
            help="Pixel-art models lean toward big-headed, chibi figures; 'Realistic' asks firmly for adult human proportions."),
        "size": InputSpec(
            label="Sprite size", kind="choice", options=("large", "medium"), default="large",
            option_labels={"large": "Large (about 90 pixels tall)", "medium": "Medium (about 45 pixels tall)"},
            help="How tall each figure is at its true size. Medium suits a 320x200 game; large has more detail and suits 640x400 "
                 "or a game that scales its sprites."),
        "layout": InputSpec(
            label="Sheet order", kind="choice", options=("row", "ags"), default="row",
            option_labels={"row": "Around the compass (down, down-right, right ... down-left)",
                           "ags": "Adventure Game Studio loops (down, left, right, up, then the diagonals)"},
            help="The order of the eight frames on the sheet. Each frame is also saved on its own, numbered in this order."),
        "turned": InputSpec(
            label="Turned views face", kind="choice", options=("right", "left"), default="right",
            option_labels={"right": "Right", "left": "Left"},
            help="Which way the model drew the three-quarter and side views, so the mirrored ones land on the right "
                 "directions. Krea 2 draws them facing right; if a sheet comes out with left and right swapped, choose Left "
                 "and reuse its seed.", advanced=True),
        "colors": InputSpec(
            label="Colours", kind="int", minimum=2, maximum=256, placeholder="32",
            help="How many colours the sprites keep (32 if empty).", advanced=True),
        "seed": InputSpec(
            label="Seed", kind="seed", minimum=0, maximum=2**31 - 1,
            help="Leave empty for a new character each time. Reuse a seed to get the same sheet again, for example with "
                 "the other sheet order.", advanced=True),
    }
