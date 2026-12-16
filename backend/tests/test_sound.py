"""Sound models (sound effects and ambience): the declared capability, the Linux catalog entry, the make_sound chat tool and the
worker's seamless loop."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from generationstation.chat import GROUPS
from generationstation.make_sound import SoundTool
from generationstation.plugins import get_plugin
from generationstation.runtimes import describe_runtime, parse_catalog, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
LINUX = parse_catalog(json.loads((ROOT / "runtimes.linux.example.json").read_text(encoding="utf-8")))


def running(*model_ids):
    return [(model_id, LINUX.runtimes[model_id], LINUX.plugin(model_id)) for model_id in model_ids]


@pytest.mark.parametrize("kind", ["moss_soundeffect"])
def test_each_sound_plugin_declares_capabilities_that_match_its_fields(kind):
    plugin = get_plugin(kind)
    assert plugin.sound is not None and plugin.sound.check(plugin) == []
    assert plugin.output_kind == "audio" and plugin.make_label == "Make a sound"


def test_the_catalog_entry_is_a_sound_model_on_its_own_page():
    runtime = LINUX.runtimes["moss_soundeffect"]
    assert runtime.workload == "sound" and GROUPS["sound"] == "Sounds"
    assert runtime.license.use == "work" and runtime.license.weights == "Apache-2.0"
    described = describe_runtime("moss_soundeffect", runtime, [])
    assert set(described["generation"]["sound"]["roles"][""]) == {"prompt", "length", "loop", "negative", "steps", "guidance", "seed"}
    assert described["generation"]["music"] is None


def test_the_form_takes_up_to_thirty_seconds_and_a_loop():
    plugin, runtime = get_plugin("moss_soundeffect"), LINUX.runtimes["moss_soundeffect"]
    values = validate_inputs(plugin, {"prompt": "waves", "length": 30, "loop": "yes", "guidance": 45}, None, runtime)
    assert (values["length"], values["loop"], values["guidance"]) == (30, "yes", 45)
    with pytest.raises(Exception):
        validate_inputs(plugin, {"prompt": "waves", "length": 31}, None, runtime)
    with pytest.raises(Exception):
        validate_inputs(plugin, {"length": 10}, None, runtime)


def test_the_tool_fills_the_models_fields_and_scales_and_clamps_numbers():
    tool = SoundTool()
    schema = tool.schema(running("moss_soundeffect"))
    assert schema["function"]["name"] == "make_sound" and schema["function"]["parameters"]["required"] == ["prompt"]
    assert "length 1 to 30 seconds" in schema["function"]["description"] and "model" not in schema["function"]["parameters"]["properties"]
    assert tool.schema([]) is None
    model_id, runtime, plugin, mode, inputs, refs, notes = tool.plan(
        {"prompt": " rain on a tin roof ", "length": 45, "loop": True, "guidance": 4.5, "seed": 7, "negative": "music"}, running("moss_soundeffect"))
    assert (model_id, mode, refs, notes) == ("moss_soundeffect", "", {}, [])
    assert inputs == {"prompt": "rain on a tin roof", "length": 30, "loop": "yes", "guidance": 45, "seed": 7, "negative": "music"}
    assert validate_inputs(plugin, inputs, None, runtime)["length"] == 30
    with pytest.raises(ValueError, match="prompt"):
        tool.plan({"prompt": " "}, running("moss_soundeffect"))
    with pytest.raises(ValueError, match="not running"):
        tool.plan({"prompt": "wind", "model": "other"}, running("moss_soundeffect"))


def worker_module():
    """The worker's loop helpers, loaded without its model environment (gs_worker is standard library only)."""
    sys.path.insert(0, str(ROOT / "workers"))
    try:
        spec = importlib.util.spec_from_file_location("moss_soundeffect_worker", ROOT / "workers" / "moss_soundeffect_worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(ROOT / "workers"))


def test_a_loop_is_made_a_little_longer_and_its_tail_folded_over_the_start():
    worker = worker_module()
    assert worker.loop_plan(10) == (12.0, 2.0) and worker.loop_plan(30) == (30.0, 2.0) and worker.loop_plan(1) == (1.25, 0.25)
    rate = 1000
    audio = np.random.default_rng(1).standard_normal((1, 12 * rate)).astype(np.float32)
    looped = worker.make_loop(audio, rate, 2.0)
    assert looped.shape == (1, 10 * rate)
    # Played on repeat, the last sample of the loop is followed by its first, which now begins as the old tail did: no seam.
    assert looped[0, 0] == pytest.approx(audio[0, 10 * rate])
    assert np.array_equal(looped[0, 2 * rate:], audio[0, 2 * rate:10 * rate])  # the middle is untouched
