"""Basalt's overflow RAM left empty is sized by the host from the RAM free at the start, up to what the model can use."""
import pytest

from generationstation.lifecycle import LifecycleError, LifecycleManager
from generationstation.plugins import get_plugin
from generationstation.runtimes import parse_catalog, resolve_settings
from tests.runtime_fixtures import free_port, host
from tests.test_telemetry import settings

LLM = get_plugin("llm")
GIB = 1024 ** 3
BASALT = {"engine": "basalt", "executable": "/basalt/bin/basalt", "alias": "DeepSeek", "model_path": "/m/ds.basalt",
          "estimate": {"ram_gib": 9, "gpu_min_free_gib": {"0": 24}}, "resident_budget_max_gib": 116}


def catalog(port=8160, **card):
    return parse_catalog({"runtimes": {"deepseek41": {
        "kind": "llm", "name": "DeepSeek V4.1 Flash", "workload": "text", "port": port, "default_preset": "main",
        "presets": {"main": {
            "name": "DeepSeek", "gpus": [0], "allowed_gpus": [0],
            "settings": {"max_context": 262144, "resident_budget_gib": None, "vision": "off"},
            "estimate": {"ram_gib": 9, "gpu_min_free_gib": {"0": 24}},
            "cards": {"0": {**BASALT, **card}}}}}}})


def room(free, overrides=None, **card):
    runtime = catalog(**card).runtimes["deepseek41"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, overrides or {}, [0])
    return LLM.ram_room(runtime, preset, values, gpus, free)


def test_automatic_takes_what_is_free_beside_the_rest_of_the_start_up_to_what_the_model_can_use():
    assert room(60.7) == {"resident_budget_gib": {"fits_up_to": 51, "automatic": 51, "most_useful": 116}}
    assert room(200)["resident_budget_gib"]["automatic"] == 116
    assert room(200, resident_budget_max_gib=None)["resident_budget_gib"]["automatic"] == 191
    # Nothing free still asks Basalt for its least (1 GiB); the estimate then shows the start as short.
    assert room(5)["resident_budget_gib"] == {"fits_up_to": 0, "automatic": 1, "most_useful": 116}
    assert room(None)["resident_budget_gib"]["automatic"] is None


def test_a_number_is_kept_and_room_is_still_reported_and_overflow_on_the_ssd_needs_none():
    assert room(60, {"resident_budget_gib": 30})["resident_budget_gib"]["fits_up_to"] == 51
    runtime = catalog().runtimes["deepseek41"]
    preset = runtime.presets["main"]
    preset.settings["resident_experts"] = False
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    assert LLM.ram_room(runtime, preset, values, gpus, 60) == {}


def test_only_a_basalt_card_may_set_a_most_useful_size():
    with pytest.raises(Exception, match="only applies to Basalt"):
        parse_catalog({"runtimes": {"x": {"kind": "llm", "name": "X", "workload": "text", "port": 8162,
                                          "default_preset": "main", "presets": {"main": {
                                              "name": "X", "gpus": [0], "allowed_gpus": [0], "cards": {"0": {
                                                  "engine": "mlx", "python": "/p", "model_path": "/m",
                                                  "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}},
                                                  "resident_budget_max_gib": 10}}}}}}})


class Store:
    def __init__(self, reservations=()):
        self.reservations = list(reservations)
        self.created = []

    def active_reservations(self):
        return self.reservations

    def find_idempotent_operation(self, key):
        return None

    def create_runtime_load_operation(self, **kwargs):
        self.created.append(kwargs)
        return {"operation": {"id": "op-1", "model_id": kwargs["model_id"], "action": "load", "status": "loading",
                              "launch": kwargs["launch"], "created_at": None, "updated_at": None}}


class Executor:
    def __init__(self):
        self.calls = []

    def submit(self, *args):
        self.calls.append(args)


def manager(reservations=()):
    store = Store(reservations)
    lifecycle = LifecycleManager(store, settings(), catalog=catalog(free_port()), runtime_adapter=object())
    lifecycle.runtime_executor = Executor()
    return lifecycle, store


def test_the_estimate_counts_the_automatic_size_and_says_how_much_fits():
    lifecycle, _ = manager([{"ram_bytes": 10 * GIB, "gpu_vram_bytes_by_id": {}}])
    # 100 GiB available, less 4 of headroom and 10 reserved: 86 free; 9 for the rest of the start leaves 77.
    estimate = lifecycle.estimate_runtime("deepseek41", None, {}, [0], host(ram_free_gib=100))
    assert estimate["ram_room"] == {"resident_budget_gib": {"fits_up_to": 77, "automatic": 77, "most_useful": 116}}
    assert estimate["ram_bytes"] == (9 + 77) * GIB
    chosen = lifecycle.estimate_runtime("deepseek41", None, {"resident_budget_gib": 90}, [0], host(ram_free_gib=100))
    assert chosen["ram_bytes"] == (9 + 90) * GIB and chosen["ram_room"]["resident_budget_gib"]["fits_up_to"] == 77


def test_a_start_runs_with_the_automatic_size_but_remembers_the_choice_as_automatic():
    lifecycle, store = manager()
    lifecycle.create_runtime_load("deepseek41", None, {}, [0], "key-auto-1", host(ram_free_gib=100))
    created = store.created[0]
    assert created["launch"]["settings"]["resident_budget_gib"] is None
    assert created["launch"]["automatic"] == {"resident_budget_gib": 87}
    assert created["requirement"]["ram_bytes"] == (9 + 87) * GIB
    values = lifecycle.runtime_executor.calls[0][5]
    assert values["resident_budget_gib"] == 87


def test_a_start_with_automatic_is_refused_while_the_free_ram_is_unknown():
    lifecycle, store = manager()
    stale = {**host(ram_free_gib=100), "stale": True}
    with pytest.raises(LifecycleError) as refused:
        lifecycle.create_runtime_load("deepseek41", None, {}, [0], "key-auto-2", stale)
    assert refused.value.code == "CAPACITY_UNKNOWN" and not store.created
    # A number needs no free-RAM reading here; admission itself still refuses stale telemetry.
    lifecycle.create_runtime_load("deepseek41", None, {"resident_budget_gib": 40}, [0], "key-auto-3", stale)
    assert "automatic" not in store.created[0]["launch"]
