"""Text models: one entry per model; the card chosen decides which engine runs it, and nothing else shows that."""
import json
import os

import pytest

from generationstation.plugins import get_plugin
from generationstation.runtimes import CatalogError, SettingsError, describe_runtime, parse_catalog, resolve_settings

LLM = get_plugin("llm")
STRATA = {"engine": "strata", "python": "C:/strata/python/python.exe", "server_dir": "C:/strata",
          "component": "component:strata-inkling", "pack": "D:/ink/SQ-10.strata", "vision_pack": "D:/ink/Vision.strata",
          "tokenizer": "D:/ink/tokenizer", "arch": "inkling2_loop", "model_name": "inkling-2-mini", "drafter": "dspark",
          "sampling": {"temperature": 1.0, "top_k": 50}, "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"1": 12.5}}}
BASALT = {"engine": "basalt", "executable": "C:/basalt/bin/basalt.exe", "working_dir": "C:/basalt",
          "path_prepend": ["C:/cuda"], "alias": "Inkling-Unbound", "model_path": "D:/unbound.basalt",
          "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"0": 24}}}


def catalog():
    return parse_catalog({"runtimes": {"inkling2": {
        "kind": "llm", "name": "Inkling 2 Mini", "workload": "text", "port": 8161, "default_preset": "main",
        "presets": {"main": {
            "name": "Inkling 2 Mini", "gpus": [1], "allowed_gpus": [0, 1], "kv_options": ["fp8", "fp16"],
            "settings": {"max_context": 131072, "vision": "card", "kv": "fp8", "vram_reserve_mib": 700},
            "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"0": 24, "1": 12.5}},
            "card_notes": {"1": "The standard model.", "0": "Does not refuse requests."},
            "cards": {"1": STRATA, "0": BASALT}}}}}})


def setup():
    runtime = catalog().runtimes["inkling2"]
    return runtime, runtime.presets["main"]


def test_one_card_at_a_time_and_only_cards_with_a_setup():
    _, preset = setup()
    assert LLM.gpu_limit(preset) == 1
    with pytest.raises(SettingsError, match="1 GPU at a time"):
        resolve_settings(LLM, preset, {}, [0, 1])
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    assert gpus == [0] and values["vision"] == "card"


def test_the_4080_runs_strata_with_the_settings_as_engine_flags(tmp_path):
    runtime, preset = setup()
    values, gpus = resolve_settings(LLM, preset, {"max_context": 65536}, [1])
    spec = LLM.launch(runtime, preset, values, gpus, {"PATH": "P"}, tmp_path)
    assert spec.argv[0] == "C:/strata/python/python.exe" and spec.argv[2:4] == ["--engine", "strata"]
    assert spec.argv[1].replace("\\", "/") == "C:/strata/serve/server.py"
    assert spec.argv[spec.argv.index("--gpu") + 1] == "1" and spec.argv[spec.argv.index("--port") + 1] == "8161"
    assert "--no-api-key" in spec.argv and spec.cwd == "C:/strata"
    config = json.loads(spec.files["strata-config.json"])
    assert config["exe"] == "component:strata-inkling" and config["gpu"] == 1 and config["parallel"] == 1
    args = config["args"]
    assert args[:2] == ["--native", "D:/ink/SQ-10.strata"]
    for flag, value in [("--max-context", "65536"), ("--vision", "D:/ink/Vision.strata"), ("--kv", "fp8"),
                        ("--vram-reserve-mib", "700"), ("--draft", "dspark")]:
        assert args[args.index(flag) + 1] == value
    assert "conversation_cache_gb" not in config  # unset: Strata's own default
    values_off, _ = resolve_settings(LLM, preset, {"vision": "off"}, [1])
    assert "--vision" not in json.loads(LLM.launch(runtime, preset, values_off, [1], {}, tmp_path).files["strata-config.json"])["args"]


def test_a_strata_card_can_turn_off_the_conversation_cache_on_disk(tmp_path):
    runtime, preset = setup()
    preset.cards["1"].conversation_cache_gb = 0
    values, gpus = resolve_settings(LLM, preset, {}, [1])
    config = json.loads(LLM.launch(runtime, preset, values, gpus, {}, tmp_path).files["strata-config.json"])
    assert config["conversation_cache_gb"] == 0
    with pytest.raises(CatalogError, match="conversation_cache_gb only applies"):
        parse_catalog({"runtimes": {"x": {"kind": "llm", "name": "X", "workload": "text", "port": 8162, "default_preset": "main",
                                          "presets": {"main": {"name": "X", "gpus": [0], "allowed_gpus": [0],
                                                               "cards": {"0": {**BASALT, "conversation_cache_gb": 0}}}}}}})


def test_the_5090_runs_basalt_with_its_own_keys(tmp_path):
    runtime, preset = setup()
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    spec = LLM.launch(runtime, preset, values, gpus, {"PATH": "P"}, tmp_path)
    assert spec.argv[:2] == ["C:/basalt/bin/basalt.exe", "serve"] and spec.cwd == "C:/basalt"
    assert spec.env["PATH"] == "C:/cuda" + os.pathsep + "P" and spec.env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    entry = json.loads(spec.files["basalt-config.json"])["models"][0]
    assert entry == {"alias": "Inkling-Unbound", "model": "D:/unbound.basalt", "gpu": "0", "max-context": 131072,
                     "vision": "dynamic", "kv": "fp8", "vram-reserve-mib": 700}


def test_estimates_and_chat_sampling_follow_the_card():
    runtime, preset = setup()
    assert LLM.estimate(runtime, preset, {"vision": "card"}, [1]) == (7, {1: 12.5})
    assert LLM.estimate(runtime, preset, {"vision": "off"}, [0]) == (6, {0: 24})
    assert LLM.chat_sampling(preset, [1]) == {"temperature": 1.0, "top_k": 50}
    assert LLM.chat_sampling(preset, [0]) == {}


def test_the_browser_sees_the_model_not_the_engine():
    entry = describe_runtime("inkling2", catalog().runtimes["inkling2"], [{"index": 0, "name": "RTX 5090"}, {"index": 1, "name": "RTX 4080"}])
    preset = entry["presets"]["main"]
    assert entry["chat"] is True and preset["max_gpus"] == 1
    assert preset["card_notes"] == {"1": "The standard model.", "0": "Does not refuse requests."}
    advanced = {s["key"]: s["advanced"] for s in preset["settings"]}
    assert advanced == {"max_context": True, "vision": False, "kv": True, "vram_reserve_mib": True}
    text = json.dumps(entry).lower()
    assert "strata" not in text and "basalt" not in text


def test_a_card_setup_must_name_its_files():
    broken = dict(STRATA); broken.pop("pack")
    with pytest.raises(Exception, match="pack"):
        parse_catalog({"runtimes": {"x": {
            "kind": "llm", "name": "X", "workload": "text", "port": 8165, "default_preset": "main",
            "presets": {"main": {"name": "X", "gpus": [1], "estimate": {"ram_gib": 1, "gpu_min_free_gib": {"1": 1}},
                                 "cards": {"1": broken}}}}}})


def test_inkling_on_strata_can_run_through_the_thinking_wrapper(tmp_path):
    card = dict(STRATA, inkling_thinking=True, thinking_levels=["low", "high"], thinking_default="low")
    runtime = parse_catalog({"runtimes": {"ink": {
        "kind": "llm", "name": "Inkling", "workload": "text", "port": 8161, "default_preset": "main",
        "presets": {"main": {"name": "Inkling", "gpus": [1], "settings": {}, "cards": {"1": card},
                             "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"1": 12.5}}}}}}}).runtimes["ink"]
    preset = runtime.presets["main"]
    spec = LLM.launch(runtime, preset, {}, [1], {}, tmp_path)
    assert spec.argv[1].replace("\\", "/").endswith("workers/strata_inkling_thinking.py")
    assert spec.argv[2] == "C:/strata" and spec.argv[3:5] == ["--engine", "strata"]
    assert LLM.chat_thinking(preset, [1]) == {"levels": ["low", "high"], "default": "low", "off": True}


def test_thinking_levels_are_checked_and_a_card_without_them_offers_none():
    _, preset = setup()
    assert LLM.chat_thinking(preset, [0]) == {"levels": [], "default": None, "off": False}
    for bad in ({"thinking_levels": ["low", "low"]}, {"thinking_levels": ["off", "low"]},
                {"thinking_levels": ["low"], "thinking_default": "high"}):
        with pytest.raises(Exception, match="thinking"):
            parse_catalog({"runtimes": {"x": {
                "kind": "llm", "name": "X", "workload": "text", "port": 8165, "default_preset": "main",
                "presets": {"main": {"name": "X", "gpus": [0], "settings": {}, "cards": {"0": dict(BASALT, **bad)},
                                     "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"0": 24}}}}}}})


def mac_catalog():
    return parse_catalog({"runtimes": {"qwen3_mlx": {
        "kind": "llm", "name": "Qwen3 30B (MLX)", "workload": "text", "port": 8163, "default_preset": "main",
        "presets": {"main": {
            "name": "Qwen3 30B", "gpus": [0], "allowed_gpus": [0], "settings": {},
            "estimate": {"ram_gib": 22, "gpu_min_free_gib": {}},
            "cards": {"0": {"engine": "mlx", "python": "/ai/envs/meeting-worker/bin/python",
                            "model_path": "/ai/models/llm/Qwen3-30B-A3B-Instruct-2507-4bit",
                            "estimate": {"ram_gib": 22, "gpu_min_free_gib": {}}, "sampling": {"temperature": 0.2}}}}}}}})


def test_a_mac_runs_mlx_lm_from_a_local_folder_and_needs_ram_only(tmp_path):
    runtime = mac_catalog().runtimes["qwen3_mlx"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    spec = LLM.launch(runtime, preset, values, gpus, {"PATH": "P"}, tmp_path)
    assert spec.argv[:5] == ["/ai/envs/meeting-worker/bin/python", "-m", "mlx_lm", "server", "--model"]
    assert spec.argv[5] == "/ai/models/llm/Qwen3-30B-A3B-Instruct-2507-4bit"
    assert spec.argv[spec.argv.index("--port") + 1] == "8163" and spec.argv[spec.argv.index("--host") + 1] == "127.0.0.1"
    assert spec.argv[spec.argv.index("--temp") + 1] == "0.2"
    assert spec.env["HF_HUB_OFFLINE"] == "1" and spec.files == {}
    # The Mac's GPU shares RAM with the system, so only RAM is asked for.
    assert LLM.estimate(runtime, preset, values, gpus) == (22, {})


def test_an_mlx_card_setup_must_name_its_python_and_model():
    with pytest.raises(ValueError, match="mlx card setup needs python, model_path"):
        LLM.runtime_model.model_validate({
            "kind": "llm", "name": "x", "workload": "text", "port": 8163, "default_preset": "main",
            "presets": {"main": {"name": "x", "gpus": [0], "allowed_gpus": [0], "settings": {},
                                 "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}},
                                 "cards": {"0": {"engine": "mlx", "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}}}}}}})


def test_an_mlx_server_that_answers_is_loaded_but_a_silent_one_is_not(monkeypatch):
    import io

    runtime = mac_catalog().runtimes["qwen3_mlx"]

    def answer(body):
        return lambda url, timeout=0: io.BytesIO(json.dumps(body).encode()) if body is not None else (_ for _ in ()).throw(OSError())

    monkeypatch.setattr("generationstation.plugins.llm.urllib.request.urlopen", answer({"data": [{"id": "/m"}]}))
    assert LLM.probe(runtime) == "loaded"  # mlx-lm lists its model only once it is loaded, and gives no status
    monkeypatch.setattr("generationstation.plugins.llm.urllib.request.urlopen", answer(None))
    assert LLM.probe(runtime) is None


def omlx_catalog(**card):
    setup = {"engine": "omlx", "executable": "/ai/envs/omlx/bin/omlx", "model_dir": "/ai/models/inkling2",
             "estimate": {"ram_gib": 24, "gpu_min_free_gib": {}}, **card}
    return parse_catalog({"runtimes": {"inkling2": {
        "kind": "llm", "name": "Inkling 2 Mini", "workload": "text", "port": 8161, "default_preset": "main",
        "presets": {"main": {"name": "Inkling 2 Mini", "gpus": [0], "allowed_gpus": [0], "settings": {},
                             "estimate": {"ram_gib": 24, "gpu_min_free_gib": {}}, "cards": {"0": setup}}}}}})


def test_a_mac_runs_inkling_through_omlx_with_its_own_settings_folder(tmp_path):
    runtime = omlx_catalog().runtimes["inkling2"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    spec = LLM.launch(runtime, preset, values, gpus, {"PATH": "P"}, tmp_path)
    assert spec.argv[:2] == ["/ai/envs/omlx/bin/omlx", "serve"]
    assert spec.argv[spec.argv.index("--model-dir") + 1] == "/ai/models/inkling2"
    assert spec.argv[spec.argv.index("--port") + 1] == "8161" and spec.argv[spec.argv.index("--host") + 1] == "127.0.0.1"
    # oMLX would otherwise write its settings and cache into the person's own ~/.omlx.
    assert spec.argv[spec.argv.index("--base-path") + 1] == str(tmp_path / "omlx-data")
    assert spec.env["HF_HUB_OFFLINE"] == "1" and spec.files == {}
    assert LLM.estimate(runtime, preset, values, gpus) == (24, {})
    own = omlx_catalog(data_dir="/ai/omlx-data").runtimes["inkling2"]
    again = LLM.launch(own, own.presets["main"], values, gpus, {}, tmp_path)
    assert again.argv[again.argv.index("--base-path") + 1] == "/ai/omlx-data"


def test_an_omlx_card_setup_must_name_its_program_and_model_folder():
    with pytest.raises(CatalogError, match="omlx card setup needs executable, model_dir"):
        omlx_catalog(executable=None, model_dir=None)


def test_a_mac_runs_flash_next_from_the_config_strata_wrote(tmp_path):
    config = tmp_path / "strata-gyro.json"
    config.write_text(json.dumps({"exe": "/s/strata", "args": ["--spec", "2"], "port": 8090, "log": "/s/old.log",
                                  "env": {"STRATA_METAL_STREAM": "0"}}), encoding="utf-8")
    setup = {"engine": "strata_mac", "python": "/s/.venv/bin/python", "server_dir": "/s/terminal",
             "engine_config": str(config), "estimate": {"ram_gib": 43, "gpu_min_free_gib": {}}}
    runtime = parse_catalog({"runtimes": {"flash_next": {
        "kind": "llm", "name": "Flash-Next", "workload": "text", "port": 8165, "default_preset": "main",
        "presets": {"main": {"name": "Gyro-S", "gpus": [0], "allowed_gpus": [0], "settings": {},
                             "estimate": {"ram_gib": 43, "gpu_min_free_gib": {}}, "cards": {"0": setup}}}}}}).runtimes["flash_next"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    spec = LLM.launch(runtime, preset, values, gpus, {}, tmp_path / "launch")
    assert spec.argv[:2] == ["/s/.venv/bin/python", "/s/terminal/serve/server.py"]
    assert spec.argv[spec.argv.index("--port") + 1] == "8165" and "--no-api-key" in spec.argv
    written = json.loads(spec.files["strata-config.json"])
    # Strata's own flags survive; only the port and the log path are ours.
    assert written["args"] == ["--spec", "2"] and written["env"] == {"STRATA_METAL_STREAM": "0"}
    assert written["port"] == 8165 and written["log"] == str(tmp_path / "launch" / "engine.log")
    with pytest.raises(CatalogError, match="strata_mac card setup needs engine_config"):
        parse_catalog({"runtimes": {"x": {"kind": "llm", "name": "x", "workload": "text", "port": 1, "default_preset": "main",
            "presets": {"main": {"name": "x", "gpus": [0], "allowed_gpus": [0], "settings": {}, "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}},
            "cards": {"0": {**setup, "engine_config": None}}}}}}})


def test_windows_runs_flash_next_on_the_4080_from_the_config_strata_wrote(tmp_path):
    config = tmp_path / "flash-next-4080.json"
    config.write_text(json.dumps({"exe": "component:strata-engine", "args": ["--pack", "P", "--mtp", "M"], "port": 8195,
                                  "log": "C:/old.log", "gpu": 1}), encoding="utf-8")
    setup = {"engine": "strata", "python": "C:/s/python.exe", "server_dir": "C:/s/terminal",
             "engine_config": str(config), "estimate": {"ram_gib": 80, "gpu_min_free_gib": {"1": 11}}}
    runtime = parse_catalog({"runtimes": {"flash_next": {
        "kind": "llm", "name": "Flash-Next", "workload": "text", "port": 8165, "default_preset": "main",
        "presets": {"main": {"name": "Flash-Next", "gpus": [1], "allowed_gpus": [0, 1], "settings": {},
                             "estimate": {"ram_gib": 80, "gpu_min_free_gib": {"1": 11}}, "cards": {"1": setup}}}}}}).runtimes["flash_next"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {}, [1])
    spec = LLM.launch(runtime, preset, values, gpus, {}, tmp_path / "launch")
    assert spec.argv[1].replace("\\", "/") == "C:/s/terminal/serve/server.py"
    assert spec.argv[spec.argv.index("--gpu") + 1] == "1" and spec.argv[spec.argv.index("--port") + 1] == "8165"
    written = json.loads(spec.files["strata-config.json"])
    assert written["args"] == ["--pack", "P", "--mtp", "M"] and written["gpu"] == 1 and written["port"] == 8165
    # without a run config, a Strata card still needs its own pack, tokenizer and the rest
    with pytest.raises(CatalogError, match="strata card setup needs component"):
        parse_catalog({"runtimes": {"x": {"kind": "llm", "name": "x", "workload": "text", "port": 1, "default_preset": "main",
            "presets": {"main": {"name": "x", "gpus": [1], "allowed_gpus": [1], "settings": {}, "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}},
            "cards": {"1": {**setup, "engine_config": None}}}}}}})


def test_one_model_id_can_run_on_different_engines_per_machine():
    """The desktop's inkling2 is Basalt and Strata, the Mac's is oMLX: same id, same plugin, separate catalogs."""
    desktop, mac = catalog().runtimes["inkling2"], omlx_catalog().runtimes["inkling2"]
    assert {c.engine for c in desktop.presets["main"].cards.values()} == {"strata", "basalt"}
    assert {c.engine for c in mac.presets["main"].cards.values()} == {"omlx"}
    assert describe_runtime("inkling2", mac, [])["name"] == "Inkling 2 Mini"


TABBY = {"engine": "tabbyapi", "python": "C:/ai/envs/exl3/Scripts/python.exe", "server_dir": "C:/ai/tabbyapi",
         "model_dir": "D:/ai/models/glm-5.3-flash-exl3", "model_name": "2.05bpw",
         "model_options": {"gpu_split": [30, 14], "cpu_moe_split_experts": 170},
         "sampling": {"temperature": 1.0, "top_p": 0.95}, "thinking_levels": ["low", "high", "max"], "thinking_default": "high",
         "thinking_off": False, "estimate": {"ram_gib": 62, "gpu_min_free_gib": {"0": 31, "1": 13.5}}}


def tabby_catalog():
    return parse_catalog({"runtimes": {"glm53_flash": {
        "kind": "llm", "name": "GLM-5.3 Flash", "workload": "text", "port": 8163, "default_preset": "main",
        "presets": {"main": {"name": "GLM-5.3 Flash", "gpus": [0, 1], "allowed_gpus": [0, 1], "kv_options": ["fp16", "int8"],
                             "vision_options": ["card", "off"], "settings": {"max_context": 16384, "kv": "fp16", "vision": "off"},
                             "estimate": {"ram_gib": 62, "gpu_min_free_gib": {"0": 31, "1": 13.5}}, "cards": {"0,1": TABBY}}}}}})


def test_glm_runs_on_tabbyapi_with_experts_split_between_the_cards_and_ram(tmp_path):
    runtime = tabby_catalog().runtimes["glm53_flash"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {"max_context": 32800, "kv": "int8", "vision": "card"}, [0, 1])
    spec = LLM.launch(runtime, preset, values, gpus, {"PATH": "P"}, tmp_path)
    assert spec.argv[0] == "C:/ai/envs/exl3/Scripts/python.exe" and spec.argv[1].replace("\\", "/") == "C:/ai/tabbyapi/main.py"
    assert spec.argv[2] == "--config" and spec.cwd == "C:/ai/tabbyapi" and spec.env["CUDA_VISIBLE_DEVICES"] == "0,1"
    config = json.loads(spec.files["tabby-config.yml"])
    assert config["network"] == {"host": "127.0.0.1", "port": 8163, "disable_auth": True, "api_servers": ["OAI"]}
    model = config["model"]
    assert (model["model_dir"], model["model_name"]) == ("D:/ai/models/glm-5.3-flash-exl3", "2.05bpw")
    assert model["max_seq_len"] == model["cache_size"] == 32768  # a multiple of 256
    assert model["cache_mode"] == "8,8" and model["vision"] is True and model["reasoning"] is True and model["tool_format"] == "auto"
    assert model["gpu_split"] == [30, 14] and model["gpu_split_auto"] is False and model["cpu_moe_split_experts"] == 170
    assert LLM.chat_thinking(preset, [0, 1]) == {"levels": ["low", "high", "max"], "default": "high", "off": False}
    assert LLM.chat_sampling(preset, [0, 1]) == {"temperature": 1.0, "top_p": 0.95}


def test_tabbyapi_is_ready_once_it_names_its_loaded_model(monkeypatch):
    import io
    import urllib.error

    runtime = tabby_catalog().runtimes["glm53_flash"]

    def server(loaded):
        def urlopen(url, timeout=0):
            if url.endswith("/health"):
                return io.BytesIO(json.dumps({"status": "healthy", "issues": []}).encode())
            if loaded is None:
                raise urllib.error.HTTPError(url, 400, "no model", {}, io.BytesIO(b"{}"))
            return io.BytesIO(json.dumps({"id": loaded, "object": "model"}).encode())
        return urlopen

    monkeypatch.setattr("generationstation.plugins.llm.urllib.request.urlopen", server(None))
    assert LLM.probe(runtime) == "loading"
    monkeypatch.setattr("generationstation.plugins.llm.urllib.request.urlopen", server("2.05bpw"))
    assert LLM.probe(runtime) == "loaded"
    monkeypatch.setattr("generationstation.plugins.llm.urllib.request.urlopen", lambda url, timeout=0: (_ for _ in ()).throw(OSError()))
    assert LLM.probe(runtime) is None


def test_a_tabbyapi_card_setup_must_name_its_server_and_build():
    with pytest.raises(CatalogError, match="tabbyapi card setup needs python, server_dir, model_dir, model_name"):
        parse_catalog({"runtimes": {"glm": {
            "kind": "llm", "name": "GLM", "workload": "text", "port": 8163, "default_preset": "main",
            "presets": {"main": {"name": "GLM", "gpus": [0], "settings": {}, "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}},
                                 "cards": {"0": {"engine": "tabbyapi", "estimate": {"ram_gib": 1, "gpu_min_free_gib": {}}}}}}}}})


def test_a_card_run_from_stratas_own_config_reads_pictures_only_if_that_file_loads_the_reader(tmp_path):
    _, preset = setup()
    values, gpus = resolve_settings(LLM, preset, {"vision": "card"}, [1])
    assert LLM.reads_pictures(preset, values, gpus) is True
    assert LLM.reads_pictures(preset, {**values, "vision": "off"}, gpus) is False
    blind, seeing = tmp_path / "blind.json", tmp_path / "seeing.json"
    blind.write_text(json.dumps({"exe": "component:strata-engine", "args": ["--native", "m.gguf"]}))
    seeing.write_text(json.dumps({"exe": "component:strata-engine", "args": ["--native", "m.gguf", "--vision", "v.gguf"]}))
    for path, expected in ((blind, False), (seeing, True)):
        preset.cards["1"] = preset.cards["1"].model_copy(update={"engine_config": str(path)})
        assert LLM.reads_pictures(preset, values, gpus) is expected


def other_card_catalog(**card):
    return parse_catalog({"runtimes": {"q": {
        "kind": "llm", "name": "Q", "workload": "text", "port": 8164, "default_preset": "main",
        "presets": {"main": {
            "name": "Q", "gpus": [0], "allowed_gpus": [0], "vision_options": ["card", "other_card", "off"],
            "settings": {"vision": "other_card"}, "estimate": {"ram_gib": 6, "gpu_min_free_gib": {"0": 24}},
            "cards": {"0": {**BASALT, **card}}}}}}})


def test_basalt_can_read_pictures_on_the_other_card_and_reserves_room_there(tmp_path):
    runtime = other_card_catalog(vision_card=1, vision_card_gib=2).runtimes["q"]
    preset = runtime.presets["main"]
    values, gpus = resolve_settings(LLM, preset, {}, [0])
    assert values["vision"] == "other_card" and gpus == [0]
    entry = json.loads(LLM.launch(runtime, preset, values, gpus, {}, tmp_path).files["basalt-config.json"])["models"][0]
    assert entry["gpu"] == "0" and entry["vision"] == "1"
    assert LLM.estimate(runtime, preset, values, gpus) == (7, {0: 24, 1: 2})
    assert LLM.estimate(runtime, preset, {"vision": "card"}, gpus) == (7, {0: 24})
    values_card, _ = resolve_settings(LLM, preset, {"vision": "card"}, [0])
    assert json.loads(LLM.launch(runtime, preset, values_card, gpus, {}, tmp_path)
                      .files["basalt-config.json"])["models"][0]["vision"] == "dynamic"
    assert LLM.reads_pictures(preset, values, gpus)


def test_the_other_card_reader_needs_a_card_the_model_does_not_run_on():
    with pytest.raises(CatalogError, match="needs vision_card"):
        other_card_catalog()
    with pytest.raises(CatalogError, match="does not run on"):
        other_card_catalog(vision_card=0, vision_card_gib=2)
    with pytest.raises(CatalogError, match="go together"):
        other_card_catalog(vision_card=1)
    with pytest.raises(CatalogError, match="only applies to Basalt"):
        parse_catalog({"runtimes": {"x": {"kind": "llm", "name": "X", "workload": "text", "port": 8162,
                                          "default_preset": "main", "presets": {"main": {
                                              "name": "X", "gpus": [1], "allowed_gpus": [1],
                                              "cards": {"1": {**STRATA, "vision_card": 0, "vision_card_gib": 2}}}}}}})
