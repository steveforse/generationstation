"""Unlimited-SVG: the form, the catalog entry, and the client's cleaning and cropping of the model's SVG."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

import pytest

from generationstation.plugins import get_plugin
from generationstation.plugins.worker import WORKERS_DIR
from generationstation.runtimes import SettingsError, parse_catalog, validate_inputs
from generationstation.uploads import UploadStore

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = parse_catalog(json.loads((ROOT / "runtimes.example.json").read_text()))


@pytest.fixture(scope="module")
def client():
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import unlimited_svg_client
        yield unlimited_svg_client
    finally:
        sys.path.remove(str(WORKERS_DIR))


def test_a_picture_is_required_and_the_kind_defaults_to_a_drawing(tmp_path):
    plugin, runtime = get_plugin("unlimited_svg"), WINDOWS.runtimes["unlimited_svg"]
    uploads = UploadStore(tmp_path)
    picture = uploads.save("logo.png", [b"\x89PNG\r\n\x1a\n" + b"\x00" * 8])
    values = validate_inputs(plugin, {"picture": [picture["id"]]}, uploads.get, runtime)
    assert values["style"] == "drawing"
    with pytest.raises(SettingsError, match="Picture is required"):
        validate_inputs(plugin, {"style": "photo"}, uploads.get, runtime)
    with pytest.raises(SettingsError):
        validate_inputs(plugin, {"picture": [picture["id"]], "style": "painting"}, uploads.get, runtime)


def test_the_catalog_entry_runs_in_wsl_on_either_card_with_a_measured_estimate():
    runtime = WINDOWS.runtimes["unlimited_svg"]
    preset = runtime.presets[runtime.default_preset]
    assert runtime.workload == "image" and runtime.worker_script == "unlimited_svg_linux_worker.py"
    assert preset.allowed_gpus == [0, 1] and preset.gpus == [1]
    # Measured 2026-12-01 at a 9.6 GiB budget: 9.7 GiB on the 5090 and 10.3 GiB on the 4080; RAM peaked at 7.7 GiB.
    assert preset.options["gpu_gib"] == 9.6
    assert preset.estimate.gpu_min_free_gib[0] >= 9.7 and preset.estimate.gpu_min_free_gib[1] >= 10.3 and preset.estimate.ram_gib >= 7.7


def test_unsafe_parts_of_the_svg_are_removed_and_its_own_references_kept(client):
    svg = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 100 100" onload="alert(1)">
      <defs><linearGradient id="g"><stop offset="0"/></linearGradient></defs>
      <style>@import url(https://example.com/x.css); rect { fill: red }</style>
      <script>alert(2)</script>
      <foreignObject><div xmlns="http://www.w3.org/1999/xhtml">hi</div></foreignObject>
      <rect width="10" height="10" fill="url(#g)" onclick="alert(3)"/>
      <rect width="10" height="10" style="fill: url('https://example.com/a.png')"/>
      <a href="javascript:alert(4)"><text>link</text></a>
      <use xlink:href="#g"/>
      <image href="https://example.com/b.png"/>
    </svg>"""
    root, removed = client.safe(svg)
    text = ElementTree.tostring(root, encoding="unicode")
    for gone in ("alert", "example.com", "<script", "foreignObject", "@import"):
        assert gone not in text, gone
    assert 'fill="url(#g)"' in text and 'href="#g"' in text  # references inside the SVG stay
    assert removed >= 8


def test_the_svg_is_cropped_from_the_square_canvas_to_the_picture(client):
    box, size = client.placement(2000, 1000), (2000, 1000)
    assert box == pytest.approx((0, 0.25, 1, 0.5)) and client.placement(500, 1000) == pytest.approx((0.25, 0, 0.5, 1))
    root = ElementTree.fromstring('<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024"/>')
    client.fit(root, box, size)
    assert root.get("viewBox") == "0 256 1024 512" and (root.get("width"), root.get("height")) == ("2000", "1000")


def test_the_wsl_start_script_fills_in(monkeypatch):
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import unlimited_svg_linux_worker as worker
    finally:
        sys.path.remove(str(WORKERS_DIR))
    script = worker.SERVE.format(server_dir="'~/ai/unlimited-svg'", gpu=1, socket="'/tmp/s.sock'", model="'/mnt/d/m'", util=0.6)
    assert "--uds '/tmp/s.sock'" in script and "CUDA_VISIBLE_DEVICES=1" in script and "MAX_JOBS=6" in script
    assert '--limit-mm-per-prompt \'{"image":1}\'' in script and "${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" in script
    assert worker.TEMPERATURE == {"drawing": 0.0, "photo": 0.6}


def test_it_joins_the_images_page_as_a_model_that_traces_a_picture():
    from generationstation.plugins.images import ImageInfo

    plugin = get_plugin("unlimited_svg")
    assert plugin.image.traces and plugin.image.check(plugin) == []
    assert plugin.image.roles == {"": {"pictures": "picture", "seed": "seed"}}
    # Only a tracing model may go without a description.
    drawing = ImageInfo(guidance="x", create="", roles={"": {"pictures": "picture"}})
    assert "'' has no prompt role" in drawing.check(plugin)


def test_looseness_follows_the_kind_of_picture_and_the_length_limit_is_bounded(tmp_path):
    plugin, runtime = get_plugin("unlimited_svg"), WINDOWS.runtimes["unlimited_svg"]
    fields = plugin.inputs
    assert (fields["looseness"].default, fields["photo_looseness"].default) == (0, 60)
    assert fields["looseness"].show_when == {"style": "drawing"} and fields["photo_looseness"].show_when == {"style": "photo"}
    assert all(fields[key].slider and fields[key].advanced for key in ("looseness", "photo_looseness", "max_tokens"))
    uploads = UploadStore(tmp_path)
    picture = uploads.save("logo.png", [b"\x89PNG\r\n\x1a\n" + b"\x00" * 8])
    photo = validate_inputs(plugin, {"picture": [picture["id"]], "style": "photo", "photo_looseness": 75, "looseness": 20},
                            uploads.get, runtime)
    assert photo["photo_looseness"] == 75 and "looseness" not in photo  # the drawing slider is hidden for a photo
    assert validate_inputs(plugin, {"picture": [picture["id"]]}, uploads.get, runtime)["max_tokens"] == 30000
    for bad in ({"max_tokens": 40000}, {"max_tokens": 500}, {"looseness": 120}):
        with pytest.raises(SettingsError):
            validate_inputs(plugin, {"picture": [picture["id"]], **bad}, uploads.get, runtime)
