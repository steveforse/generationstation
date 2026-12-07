"""Krea 2 Turbo with the pixel-art LoRAs: the clean-up (workers/pixel_art.py), the worker's pieces that need no model, the picture
form it gets and its catalog entry."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from generationstation.plugins.worker import WORKERS_DIR
from generationstation.runtimes import parse_catalog

ROOT = Path(__file__).resolve().parents[2]
LINUX = parse_catalog(json.loads((ROOT / "runtimes.linux.example.json").read_text(encoding="utf-8")))


@pytest.fixture
def workers():
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import diffusers_image_worker
        import pixel_art
        yield pixel_art, diffusers_image_worker
    finally:
        sys.path.remove(str(WORKERS_DIR))


def blocky(cells, block, colors, noise=0, seed=1):
    """A picture of cells x cells logical pixels drawn `block` screen pixels each, with some noise on top."""
    rng = np.random.default_rng(seed)
    grid = colors[rng.integers(0, len(colors), (cells, cells))]
    big = grid.repeat(block, 0).repeat(block, 1).astype(np.int16)
    big += rng.integers(-noise, noise + 1, big.shape) if noise else 0
    return Image.fromarray(np.clip(big, 0, 255).astype(np.uint8)), grid.astype(np.uint8)


def test_a_noisy_picture_on_the_grid_comes_back_as_its_logical_pixels(workers):
    pixel_art, _ = workers
    colors = np.array([[255, 255, 255], [20, 20, 30], [220, 90, 30], [40, 150, 60], [60, 90, 200]])
    image, grid = blocky(64, 16, colors, noise=6)
    small, large = pixel_art.clean(image, 16, colors=5)
    assert small.size == (64, 64) and large.size == (1024, 1024)
    got = np.asarray(small).astype(int)
    assert np.abs(got - grid).max() <= 4  # each block lands on its own colour (k-means centres sit within the noise)
    assert len(np.unique(got.reshape(-1, 3), axis=0)) <= 5
    assert (np.asarray(large)[::16, ::16] == np.asarray(small)).all()  # scaled up with hard edges


def test_a_stray_pixel_in_a_block_loses_to_the_block_colour(workers):
    pixel_art, _ = workers
    pixels = np.zeros((32, 32, 3), np.uint8)
    pixels[3, 5] = [255, 0, 0]  # one red pixel in the top-left block of black
    small, _ = pixel_art.clean(Image.fromarray(pixels), 16, colors=8)
    assert (np.asarray(small) == 0).all()


def test_colour_reduction_keeps_at_most_the_colours_asked_for(workers):
    pixel_art, _ = workers
    rng = np.random.default_rng(3)
    pixels = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    palette, index = pixel_art.reduce_colors(pixels, colors=12)
    assert len(palette) <= 12 and index.shape == (64, 64) and index.max() < len(palette)


def test_a_picture_that_is_not_whole_blocks_is_refused(workers):
    pixel_art, _ = workers
    with pytest.raises(ValueError, match="not a whole number of 16-pixel blocks"):
        pixel_art.clean(Image.new("RGB", (1000, 1024)), 16)


def test_oklab_round_trips(workers):
    pixel_art, _ = workers
    colors = np.array([[0, 0, 0], [255, 255, 255], [255, 0, 0], [12, 200, 99]])
    assert (pixel_art.from_oklab(pixel_art.to_oklab(colors)) == colors).all()


def test_the_lora_sizes_trigger_word_and_grid(workers):
    _, worker = workers
    assert worker.pixel_size("off") is None and worker.pixel_size(None) is None and worker.pixel_size("64") == 64
    with pytest.raises(ValueError, match="off, 32, 64 or 128"):
        worker.pixel_size("48")
    # The card: 64 works best without "pixel art"; 32 and 128 get it, once.
    assert worker.pixel_prompt("sprite, a fox", 32) == "pixel art\n\nsprite, a fox"
    assert worker.pixel_prompt("sprite, a fox", 64) == "sprite, a fox"
    assert worker.pixel_prompt("Pixel Art of a fox", 128) == "Pixel Art of a fox"
    assert worker.fit_to_blocks(1344, 768, 32) == (1344, 768) and worker.fit_to_blocks(1000, 760, 32) == (992, 736)


def test_lora_layers_map_to_the_diffusers_transformer(workers):
    _, worker = workers
    assert worker.krea2_weight_name("diffusion_model.blocks.3.attn.wq") == "transformer_blocks.3.attn.to_q.weight"
    assert worker.krea2_weight_name("diffusion_model.blocks.11.attn.wo") == "transformer_blocks.11.attn.to_out.0.weight"
    assert worker.krea2_weight_name("txtfusion.refiner_blocks.1.attn.gate") == "text_fusion.refiner_blocks.1.attn.to_gate.weight"
    with pytest.raises(ValueError, match="does not know how to merge"):
        worker.krea2_weight_name("diffusion_model.blocks.0.mlp.up")


def test_the_content_filter_reads_the_nsfw_label(workers):
    _, worker = workers
    import types

    class Logits:
        def softmax(self, dim):
            return np.array([[0.1, 0.9]])

    torch = types.SimpleNamespace(inference_mode=lambda: __import__("contextlib").nullcontext())
    content_filter = {"processor": lambda images, return_tensors: {}, "model": lambda: types.SimpleNamespace(logits=Logits()),
                      "nsfw": 1, "threshold": 0.5}
    assert worker.unsafe_score(content_filter, torch, Image.new("RGB", (8, 8))) == 0.9


def test_krea_gets_the_pixel_art_fields_and_its_size_limit_and_other_picture_models_do_not():
    entry = LINUX.runtimes["krea_2"]
    form = LINUX.plugin("krea_2").mode_inputs("", entry)
    assert form["pixel_art"].options == ("off", "32", "64", "128") and form["pixel_art"].default == "off"
    assert form["colors"].advanced and form["width"].maximum == 1536 and form["height"].maximum == 1536
    assert "negative_prompt" not in form and "picture" not in form and "quality" not in form
    z_image = LINUX.plugin("z_image").mode_inputs("", LINUX.runtimes["z_image"])
    assert "pixel_art" not in z_image and "colors" not in z_image and z_image["width"].maximum == 2048


def test_krea_estimate_covers_its_measured_peak_and_fits_the_5090():
    # Measured 2026-12-06 through Diffusers with tiled decoding: 27.1 GiB reserved at 1536x1536 plus about 0.65 GiB of CUDA's
    # own; the empty RTX 5090 shows 30.4 GiB available and the host keeps 2 GiB.
    preset = LINUX.runtimes["krea_2"].presets["turbo"]
    assert 27.1 + 0.65 <= preset.estimate.gpu_min_free_gib[0] <= 30.4 - 2
    assert preset.options["max_side"] == 1536 and LINUX.runtimes["krea_2"].license.use == "conditions"


def test_the_chat_picture_tool_offers_pixel_art_and_passes_it_to_krea_only():
    from generationstation.make_image import ImageTool
    tool = ImageTool()
    krea = ("krea_2", LINUX.runtimes["krea_2"], LINUX.plugin("krea_2"))
    z_image = ("z_image", LINUX.runtimes["z_image"], LINUX.plugin("z_image"))
    schema = tool.schema([krea, z_image])["function"]
    assert schema["parameters"]["properties"]["pixel_art"]["enum"] == ["off", "32", "64", "128"]
    assert "pixel art (`pixel_art`)" in schema["description"]
    *_, inputs, _, notes = tool.plan({"prompt": "sprite, a fox", "pixel_art": "64", "colors": 40}, [krea])
    assert inputs == {"prompt": "sprite, a fox", "pixel_art": "64", "colors": 40} and notes == []
    *_, inputs, _, notes = tool.plan({"prompt": "a fox", "pixel_art": "64", "model": "z_image"}, [krea, z_image])
    assert "pixel_art" not in inputs and notes == ["the pixel art (this model has no place for it)"]
    assert "pixel_art" not in tool.schema([z_image])["function"]["parameters"]["properties"]


def test_a_pixel_art_choice_is_checked_against_krea_form():
    from generationstation.runtimes import SettingsError, validate_inputs
    entry, plugin = LINUX.runtimes["krea_2"], LINUX.plugin("krea_2")
    assert validate_inputs(plugin, {"prompt": "a fox"}, runtime=entry)["pixel_art"] == "off"
    with pytest.raises(SettingsError):
        validate_inputs(plugin, {"prompt": "a fox", "pixel_art": "48"}, runtime=entry)
    with pytest.raises(SettingsError):
        validate_inputs(LINUX.plugin("z_image"), {"prompt": "a fox", "pixel_art": "64"}, runtime=LINUX.runtimes["z_image"])
