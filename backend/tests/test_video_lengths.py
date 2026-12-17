"""Video and song lengths are whole seconds within each model's limits."""
import sys
from pathlib import Path

import pytest

from generationstation.plugins import get_plugin
from generationstation.plugins.worker import WORKERS_DIR
from generationstation.runtimes import SettingsError, load_catalog, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
WINDOWS = load_catalog(str(ROOT / "runtimes.example.json"))  # Wan and LTX left the Linux desktop on 2026-12-17
MAC = load_catalog(str(ROOT / "runtimes.mac.example.json"))


def length(kind, catalog, mode="text"):
    plugin = get_plugin(kind)
    return plugin.mode_inputs(mode, catalog.runtimes[kind])["length"]


def test_wan_takes_seconds_on_the_desktop_and_keeps_the_macs_short_choices():
    desktop = length("wan_video", WINDOWS)
    assert (desktop.kind, desktop.minimum, desktop.maximum, desktop.default) == ("int", 1, 5, 2)
    assert "2 s about 2.7 min" in desktop.help
    mac = length("wan_video", MAC)
    assert mac.kind == "choice" and mac.options == ("short", "very short")


def with_max_seconds(runtime, seconds):
    preset = runtime.presets[runtime.default_preset]
    preset = preset.model_copy(update={"options": {**preset.options, "max_seconds": seconds}})
    return runtime.model_copy(update={"presets": {**runtime.presets, runtime.default_preset: preset}})


def test_ltx_goes_to_20_seconds_where_the_model_says_so_and_5_without():
    plugin = get_plugin("ltx_video")
    runtime = with_max_seconds(WINDOWS.runtimes["ltx_video"], 20)
    assert (plugin.mode_inputs("text", runtime)["length"].maximum, length("ltx_video", MAC).maximum) == (20, 5)
    assert length("ltx_video", WINDOWS).maximum == 5
    assert validate_inputs(plugin, {"prompt": "x", "length": 20}, None, runtime)["length"] == 20
    with pytest.raises(SettingsError):
        validate_inputs(plugin, {"prompt": "x", "length": 21}, None, runtime)
    assert validate_inputs(plugin, {"prompt": "x", "length": "4 seconds"}, None, runtime)["length"] == 4  # an older saved job


@pytest.mark.parametrize("kind,low,high", [("ace_music", 10, 600), ("ace_step", 10, 600), ("minimax_music", 10, 300)])
def test_song_lengths_follow_each_models_limits(kind, low, high):
    plugin = get_plugin(kind)
    spec = (plugin.modes["song"].inputs if plugin.modes else plugin.inputs)["length"]
    assert (spec.kind, spec.minimum, spec.maximum) == ("int", low, high)


def test_the_diffusers_worker_turns_seconds_into_frames():
    sys.path.insert(0, str(WORKERS_DIR))
    try:
        import diffusers_video_worker as worker
    finally:
        sys.path.remove(str(WORKERS_DIR))
    wan = lambda value: worker.frames_for(value, worker.FRAMES, 4, 121)
    ltx = lambda value: worker.frames_for(value, worker.LTX_FRAMES, 8, 481)
    assert [wan(s) for s in (1, 2, 3, 5, 9)] == [25, 49, 73, 121, 121]
    assert [ltx(s) for s in (1, 4, 5, 20)] == [25, 97, 121, 481]
    assert (wan("3 seconds"), ltx("4 seconds"), ltx("7")) == (73, 97, 169)  # older saved jobs
