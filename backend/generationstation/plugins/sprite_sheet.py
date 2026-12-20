"""Sprite sheet: a workflow that makes pixel-art characters in eight directions, standing or walking, on one sheet.

Four tabs (modes): from a description (Krea 2 draws a five-view turnaround), from a person's own sprite (H3 films it turning
round), redo one direction of a finished sheet, and recolour a finished sheet. Walks are either quick (a second turnaround
mid-stride) or filmed (H3 films each view walking on the spot and the clip becomes one real cycle).

The worker (workers/sprite_sheet_worker.py) asks the host for the models it needs: PictureModelBroker (picture_models.py)
starts them through the normal capacity checks when they are not running, stops them again afterwards if it started them,
and lets go of Krea 2 before starting H3 in a job that needs both.
"""
from typing import ClassVar, Literal

from pydantic import Field

from .base import InputSpec, ModeSpec, TimingSpec
from .worker import WorkerPlugin, WorkerPreset, WorkerRuntime

DIRECTION_LABELS = {"S": "Down (facing the viewer)", "SE": "Down-right", "E": "Right", "NE": "Up-right",
                    "N": "Up (facing away)", "NW": "Up-left", "W": "Left", "SW": "Down-left"}

LAYOUT = InputSpec(
    label="Sheet order", kind="choice", options=("row", "ags"), default="row",
    option_labels={"row": "Around the compass (down, down-right, right ... down-left)",
                   "ags": "Adventure Game Studio loops (down, left, right, up, then the diagonals)"},
    help="The order of the eight directions: the sheet's rows when walking, its frames when standing.")
PALETTE = InputSpec(
    label="Palette", kind="choice", options=("own", "ega", "vga", "file"), default="own",
    option_labels={"own": "The model's own colours", "ega": "EGA (16 colours)", "vga": "VGA default (256 colours)",
                   "file": "From a palette file"},
    help="Every colour of the sprites becomes the nearest one in this palette. Use a file for a game's own palette.")
PALETTE_FILE = InputSpec(
    label="Palette file", kind="files", accept=("palette", "image"), max_count=1, show_when={"palette": "file"},
    help="A GIMP (.gpl), JASC or Microsoft (.pal) or Lospec (.hex) palette, or a PNG of colour swatches (up to 256 colours).")
WALK_FRAMES = InputSpec(
    label="Walk frames", kind="choice", options=("6", "8", "12"), default="8", advanced=True,
    help="How many frames of the filmed walk cycle each direction keeps (after a standing frame). More is smoother; "
         "fewer suits older games.")
SEED = InputSpec(
    label="Seed", kind="seed", minimum=0, maximum=2**31 - 1, advanced=True,
    help="Leave empty for something new each time. Reuse a seed to get the same result again, for example with the "
         "other sheet order.")
SHEET = InputSpec(
    label="Sheet", kind="files", accept=("image",), max_count=1, required=True,
    help="A sprites PNG made by this workflow, as downloaded from its result (it carries the details of its frames).")
CHARACTER = InputSpec(
    label="Character", kind="textarea", max_length=1500,
    placeholder="A tall ancient Egyptian mummy wrapped in worn linen bandages",
    help="Optional: what the character is, which helps the video model keep it right. A sheet made from a description "
         "remembers its own.")
FILM_NOTE = "H3 films it: about 2 minutes a clip, plus a minute to start H3 when it is not running. "


class SpriteSheetRuntime(WorkerRuntime):
    kind: Literal["sprite_sheet"]
    presets: dict[str, WorkerPreset] = Field(min_length=1)


class SpriteSheetPlugin(WorkerPlugin):
    kind = "sprite_sheet"
    title = "Sprite sheet"
    description = ("Makes pixel-art characters in eight directions, standing or walking, on a transparent sheet ready for a "
                   "game: from a description or your own sprite. Can also redo one direction of a sheet or recolour it.")
    runtime_model = SpriteSheetRuntime
    worker_script = "sprite_sheet_worker.py"
    max_gpus = 1
    output_kind = "image"
    make_label = "Make the sprites"
    result_noun = "sprite sheet"
    picture_model_jobs = True  # its jobs ask the host for picture and video models (PictureModelBroker)
    # RTX 5090. Krea 2 Turbo already running (2026-12-06): about 10 s a picture and under a second for the sheet. H3 clips
    # (2026-12-07, Speed-up on, 1280x704, 5 s, turbo): about 95 s each once H3 has made its first clip of that size.
    timings: ClassVar[tuple[TimingSpec, ...]] = (
        TimingSpec(when={"mode": "describe", "motion": "stand"}, seconds=12,
                   note="with Krea 2 running; starting it first adds about 10-60 s"),
        TimingSpec(when={"mode": "describe", "motion": "video"}, seconds=600,
                   note="Krea 2 draws, then H3 films five walks; starting H3 adds a minute"),
        TimingSpec(when={"mode": "describe"}, seconds=22, note="with Krea 2 running; starting it first adds about 10-60 s"),
        TimingSpec(when={"mode": "sprite", "motion": "stand"}, seconds=110, note="one H3 clip; starting H3 adds a minute"),
        TimingSpec(when={"mode": "sprite"}, seconds=580, note="six H3 clips; starting H3 adds a minute"),
        TimingSpec(when={"mode": "redo", "redo": "view"}, seconds=200, note="two H3 clips; starting H3 adds a minute"),
        TimingSpec(when={"mode": "redo"}, seconds=100, note="one H3 clip; starting H3 adds a minute"),
        TimingSpec(when={"mode": "recolour"}, seconds=2),
    )
    modes: ClassVar[dict[str, ModeSpec]] = {
        "describe": ModeSpec(
            label="From a description",
            help="Krea 2 draws the character in five views and the workflow makes the eight directions.",
            inputs={
                # Named "prompt", as a picture's description is, so results are titled by it.
                "prompt": InputSpec(
                    label="Character", kind="textarea", required=True, max_length=1500,
                    placeholder="A tall ancient Egyptian mummy wrapped in thick horizontal bands of worn linen bandage, "
                                "loose trailing strips, faint glowing green eyes",
                    help="Who or what to draw: build, clothing, colours, anything they carry. Say nothing about angles or "
                         "the sheet; the workflow asks for the views itself."),
                "body": InputSpec(
                    label="Proportions", kind="choice", options=("realistic", "stylised"), default="realistic",
                    option_labels={"realistic": "Realistic (about 7.5 heads tall)", "stylised": "Stylised (a larger head)"},
                    help="Pixel-art models lean toward big-headed, chibi figures; 'Realistic' asks firmly for adult human "
                         "proportions."),
                "height": InputSpec(
                    label="Sprite height", kind="int", minimum=16, maximum=120, default=48,
                    help="How tall the character stands, in pixels: the tallest standing view is made exactly this tall. "
                         "Around 40-50 suits a 320x200 game, around 80-100 a 640x400 one. Below about 28 the figures get "
                         "crude."),
                "motion": InputSpec(
                    label="Frames", kind="choice", options=("walk", "video", "stand"), default="walk",
                    option_labels={"walk": "Quick walk (four frames per direction)",
                                   "video": "Filmed walk (a real walk cycle, about 10 minutes)",
                                   "stand": "Standing only"},
                    help="Quick: the character drawn a second time mid-stride, as standing, stride, standing, the other "
                         "stride; seen from the side both strides are the same pose. Filmed: " + FILM_NOTE + "Each of the "
                         "five views is filmed walking and becomes a looping cycle."),
                "layout": LAYOUT, "palette": PALETTE, "palette_file": PALETTE_FILE,
                "walk_frames": WALK_FRAMES.model_copy(update={"show_when": {"motion": "video"}}),
                "turned": InputSpec(
                    label="Turned views face", kind="choice", options=("right", "left"), default="right",
                    option_labels={"right": "Right", "left": "Left"},
                    help="Which way the model drew the three-quarter and side views, so the mirrored ones land on the "
                         "right directions. Krea 2 draws them facing right; if a sheet comes out with left and right "
                         "swapped, choose Left and reuse its seed.", advanced=True),
                "colors": InputSpec(
                    label="Colours", kind="int", minimum=2, maximum=256, placeholder="32",
                    help="How many colours the sprites keep (32 if empty).", advanced=True),
                "seed": SEED,
            }),
        "sprite": ModeSpec(
            label="From your sprite", chat=False,
            help="Give one view of a character in pixel art. H3 films it turning round for the other views, and walking.",
            inputs={
                "sprite": InputSpec(
                    label="Your sprite", kind="files", accept=("image",), max_count=1, required=True,
                    help="One full-body view at its true pixel size (12 to 160 pixels tall), on a transparent or plain "
                         "background. It is kept exactly as it is for its own direction."),
                "faces": InputSpec(
                    label="It faces", kind="choice", options=("right", "left", "front"), default="right",
                    option_labels={"right": "Right (a side view)", "left": "Left (a side view)",
                                   "front": "The viewer (a front view)"},
                    help="Which view your sprite is."),
                "prompt": CHARACTER,
                "motion": InputSpec(
                    label="Frames", kind="choice", options=("video", "stand"), default="video",
                    option_labels={"video": "Filmed walk (about 10 minutes)", "stand": "Standing only (about 2 minutes)"},
                    help=FILM_NOTE + "One clip of the sprite turning round gives the other views; a walk adds one clip "
                         "per view."),
                "height": InputSpec(
                    label="Sprite height", kind="int", minimum=16, maximum=160,
                    help="Leave empty to keep your sprite's own size. Otherwise every frame is scaled so the tallest "
                         "standing view is this tall."),
                "layout": LAYOUT, "palette": PALETTE, "palette_file": PALETTE_FILE,
                "walk_frames": WALK_FRAMES.model_copy(update={"show_when": {"motion": "video"}}),
                "seed": SEED,
            }),
        "redo": ModeSpec(
            label="Redo a direction", chat=False,
            help="Film one direction of a finished sheet again: its walk, or its view and walk. Its mirror image on the "
                 "other side changes to match.",
            inputs={
                "sheet": SHEET,
                "direction": InputSpec(
                    label="Direction", kind="choice", options=tuple(DIRECTION_LABELS), default="E",
                    option_labels=DIRECTION_LABELS, help="The direction that needs another go."),
                "redo": InputSpec(
                    label="Redo", kind="choice", options=("walk", "view"), default="walk",
                    option_labels={"walk": "The walk (the standing view stays)",
                                   "view": "The view and its walk (H3 turns the character from a good view)"},
                    help=FILM_NOTE + "A new view comes from a clip of the character turning from its side view (or its "
                         "front view, when redoing a side)."),
                "mirror": InputSpec(
                    label="Its mirror image", kind="choice", options=("yes", "no"), default="yes",
                    option_labels={"yes": "Changes to match", "no": "Stays as it is"},
                    help="The other side's matching direction (left for right, down-left for down-right) becomes the "
                         "new frames mirrored, as the workflow makes it."),
                "prompt": CHARACTER,
                "seed": SEED,
            }),
        "recolour": ModeSpec(
            label="Recolour", chat=False,
            help="Change a sheet's colours: turn their hue, make them richer or greyer, lighter or darker, all of them or "
                 "only those like one colour. Dark outlines stay.",
            inputs={
                "sheet": SHEET.model_copy(update={
                    "help": "A sprites PNG from this workflow (its walk preview and frame list are made again), or any "
                            "sprite or picture."}),
                "hue": InputSpec(
                    label="Hue turn (degrees)", kind="int", minimum=-180, maximum=180, default=0,
                    help="How far round the colour wheel to turn the colours: 120 makes red green, -120 makes red blue, "
                         "180 makes red teal."),
                "saturation": InputSpec(
                    label="Colourfulness (%)", kind="int", minimum=0, maximum=300, default=100,
                    help="100 keeps it; 0 is grey; 150 is half as colourful again."),
                "lightness": InputSpec(
                    label="Lightness", kind="int", minimum=-50, maximum=50, default=0,
                    help="Lighter (up to 50) or darker (down to -50)."),
                "like": InputSpec(
                    label="Only colours like", kind="text", max_length=7, placeholder="#a03020",
                    help="Optional: a colour as six hex digits. Only colours of about its hue change, for example a red "
                         "tabard but not the steel armour."),
                "within": InputSpec(
                    label="How alike (degrees of hue)", kind="int", minimum=5, maximum=90, default=30, advanced=True,
                    help="How close in hue a colour must be to 'Only colours like' to change."),
                "keep_outlines": InputSpec(
                    label="Dark outlines", kind="choice", options=("yes", "no"), default="yes", advanced=True,
                    option_labels={"yes": "Stay as they are", "no": "Change with the rest"},
                    help="Leave dark, nearly grey colours (outlines and deep shadow) as they are."),
                "seed": SEED.model_copy(update={"help": "Only names the files."}),
            }),
    }

    def check_inputs(self, mode, values, files):
        if mode in ("describe", "sprite") and values.get("palette") == "file" and not files.get("palette_file"):
            return ["Add a palette file, or choose another palette."]
        if mode == "sprite" and not files.get("sprite"):
            return ["Add your sprite."]
        if mode in ("redo", "recolour") and not files.get("sheet"):
            return ["Add the sheet."]
        like = str(values.get("like") or "").strip().lstrip("#")
        if mode == "recolour" and like and (len(like) != 6 or any(c not in "0123456789abcdefABCDEF" for c in like)):
            return ["Give 'Only colours like' as six hex digits, such as #a03020."]
        return []
