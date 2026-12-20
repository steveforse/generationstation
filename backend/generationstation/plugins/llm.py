"""Text models: one entry per model, whatever program runs it.

A preset lists, per card choice ("0", "1" or "0,1"), the engine that runs the model there and its files: Basalt
(`basalt.exe serve --config FILE`), Strata (its Python server in front of its engine) or, on an Apple-silicon Mac,
mlx-lm's server (`python -m mlx_lm server`, the model's folder in `model_path`) or oMLX (`omlx serve`, which serves the
folders inside `model_dir`), or TabbyAPI over ExLlamaV3 (`main.py --config FILE`, the build `model_name` inside `model_dir`;
it can keep part of each layer's experts in RAM). Which cards exist depends on the machine's own runtimes.json; a model keeps one id
everywhere (a Mac's `inkling2` runs through oMLX, the desktop's through Basalt or Strata). The person only picks the
model's card and plain settings; which engine runs is decided here and never shown. Both engines answer OpenAI-style
chat on the runtime's port, so the chat page and the readiness probe treat them alike.
"""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .basalt import BASALT_KV
from .base import BasePreset, BaseRuntime, Estimate, LaunchSpec, RuntimePlugin, SettingSpec
from .worker import WORKERS_DIR


class CardSetup(BaseModel):
    """How the model runs on one card choice."""
    model_config = ConfigDict(extra="forbid")
    engine: Literal["basalt", "strata", "strata_mac", "mlx", "omlx", "tabbyapi"]
    estimate: Estimate
    env: dict[str, str] = Field(default_factory=dict)
    # Basalt
    executable: str | None = None
    working_dir: str | None = None
    path_prepend: list[str] = Field(default_factory=list)
    alias: str | None = None
    model_path: str | None = None
    fixed: dict[str, str | int | bool] = Field(default_factory=dict, description="Engine keys always written.")
    # Basalt: another card for the picture reader ("Read pictures: On, on the other card") and the VRAM it takes there.
    # A start reserves that room on that card too, as it does on the model's own card.
    vision_card: int | None = Field(default=None, ge=0)
    vision_card_gib: float | None = Field(default=None, gt=0)
    # The most RAM Basalt's overflow (the experts that do not fit on the card) can use here: what all of them take, as
    # Basalt's own automatic size measured it with RAM to spare. "RAM for the model's overflow" left empty is then sized
    # by the host from the RAM free at the start, up to this. Unset: no limit.
    resident_budget_max_gib: int | None = Field(default=None, ge=1)
    # oMLX: its `omlx` program, the folder holding the model's own folder (serve only what this entry names, so keep
    # one model per folder), and where it keeps its settings, logs and cache (default: inside the launch folder).
    model_dir: str | None = None
    data_dir: str | None = None
    # TabbyAPI: keys written to its config's `model` section as they are (gpu_split, cpu_moe_split_experts, chunk_size, ...);
    # `server_dir` is TabbyAPI's folder, `python` the ExLlamaV3 environment's, `model_name` the build's folder in `model_dir`.
    model_options: dict[str, str | int | float | bool | list[float]] = Field(default_factory=dict)
    # Strata from a run config Strata itself wrote (`./setup.sh` on a Mac, `strata launch` on Windows: its engine, model
    # files, drafter and flags). Only the port and the log path are replaced (and on Windows the card); `server_dir` is
    # Strata's `terminal` folder. The app's context and memory settings do not apply to such a card.
    engine_config: str | None = None
    # Strata (and mlx: the environment's python)
    python: str | None = None
    server_dir: str | None = None
    component: str | None = None
    pack: str | None = None
    vision_pack: str | None = None
    tokenizer: str | None = None
    arch: str | None = None
    model_name: str | None = None
    drafter: str | None = None
    # Strata's Inkling engine (0.2.25 and later) keeps conversations on disk, up to 8 GB in its state folder, so a chat
    # continues after a restart; this caps it in GB, and 0 turns it off. Unset: Strata's default. Only for a card the app
    # writes the run config for (a card with `engine_config` sets it in that file).
    conversation_cache_gb: float | None = Field(default=None, ge=0)
    # Run Strata's server through workers/strata_inkling_thinking.py, which lets Inkling 2 Mini's thinking levels
    # through (Strata itself forces thinking off and drops the model's thinking text).
    inkling_thinking: bool = False
    # Sampling the chat sends when the person sets none (Strata decodes greedily without it).
    sampling: dict[str, float | int] = Field(default_factory=dict)
    # The thinking levels the engine accepts for this model here, lowest first, as the request's reasoning_effort
    # names them; only these are offered in the chat. Empty: the model does not think here.
    thinking_levels: list[str] = Field(default_factory=list)
    thinking_default: str | None = None
    thinking_off: bool = True  # whether a request can turn thinking off

    @model_validator(mode="after")
    def complete(self):
        need = {"basalt": ("executable", "alias", "model_path"), "mlx": ("python", "model_path"),
                "omlx": ("executable", "model_dir"), "strata_mac": ("python", "server_dir", "engine_config"),
                "strata": ("python", "server_dir", "component", "pack", "tokenizer", "arch", "model_name"),
                "tabbyapi": ("python", "server_dir", "model_dir", "model_name")}[self.engine]
        if self.engine == "strata" and self.engine_config:
            need = ("python", "server_dir", "engine_config")
        missing = [name for name in need if not getattr(self, name)]
        if missing:
            raise ValueError(f"{self.engine} card setup needs {', '.join(missing)}.")
        if len(set(self.thinking_levels)) != len(self.thinking_levels) or "off" in self.thinking_levels:
            raise ValueError("thinking_levels must be distinct level names, without \"off\".")
        if self.thinking_default is not None and self.thinking_default not in self.thinking_levels:
            raise ValueError(f"thinking_default {self.thinking_default!r} is not one of thinking_levels.")
        if self.conversation_cache_gb is not None and (self.engine != "strata" or self.engine_config):
            raise ValueError("conversation_cache_gb only applies to a Strata card without engine_config.")
        if self.inkling_thinking and self.engine != "strata":
            raise ValueError("inkling_thinking only applies to Strata.")
        if self.resident_budget_max_gib is not None and self.engine != "basalt":
            raise ValueError("resident_budget_max_gib only applies to Basalt.")
        if (self.vision_card is None) != (self.vision_card_gib is None):
            raise ValueError("vision_card and vision_card_gib go together.")
        if self.vision_card is not None and self.engine != "basalt":
            raise ValueError("vision_card only applies to Basalt.")
        return self


class LLMPreset(BasePreset):
    cards: dict[str, CardSetup] = Field(min_length=1, description='Keyed by the card choice: "0", "1" or "0,1".')
    # One line per card choice on how the model behaves there, shown under the card picker.
    card_notes: dict[str, str] = Field(default_factory=dict)
    kv_options: list[str] = Field(default_factory=list)
    vision_options: list[str] = Field(default_factory=lambda: ["card", "off"])

    @model_validator(mode="after")
    def cards_are_allowed(self):
        for key in self.cards:
            if not set(card_indices(key)) <= set(self.allowed_gpus or self.gpus):
                raise ValueError(f"Card setup {key!r} names a GPU outside allowed_gpus.")
        if card_key(self.gpus) not in self.cards:
            raise ValueError("The default GPUs need a card setup.")
        if "other_card" in self.vision_options:
            for key, setup in self.cards.items():
                if setup.vision_card is None:
                    raise ValueError(f"Card setup {key!r} needs vision_card for the \"other_card\" picture reader.")
                if setup.vision_card in card_indices(key):
                    raise ValueError(f"Card setup {key!r}: vision_card must be a card the model does not run on.")
        return self


class LLMRuntime(BaseRuntime):
    kind: Literal["llm"]
    presets: dict[str, LLMPreset] = Field(min_length=1)


def card_key(gpus) -> str:
    return ",".join(str(g) for g in sorted(gpus))


def card_indices(key: str) -> list[int]:
    return [int(part) for part in key.split(",") if part.strip()]


BASALT_KEYS = {"max_context": "max-context", "kv": "kv", "vram_reserve_mib": "vram-reserve-mib",
               "peer_reserve_mib": "peer-reserve-mib", "resident_budget_gib": "resident-budget-gib",
               "resident_experts": "resident-experts", "ram_reserve_mib": "ram-reserve-mib",
               "conversation_cache_mib": "conversation-cache-mib"}
BASALT_VISION = {"card": "dynamic", "processor": "cpu", "off": "off"}  # "other_card": the card's index, from vision_card
# The memory precision setting as TabbyAPI's cache_mode (key bits, value bits).
TABBY_CACHE = {"fp16": "FP16", "fp8": "8,8", "int8": "8,8", "k8v4": "8,4", "q4_0": "4,4"}


class LLMPlugin(RuntimePlugin):
    kind = "llm"
    title = "Text model"
    description = "A language model for chat. It can look at pictures and start the other models' jobs."
    runtime_model = LLMRuntime
    chats = True
    settings: ClassVar[dict[str, SettingSpec]] = {
        "max_context": SettingSpec(
            label="Context length", target="max_context", kind="int", minimum=4096, maximum=1_048_576, unit="tokens",
            advanced=True, help="How much of a conversation the model keeps in mind. Longer takes more memory on the card."),
        "vision": SettingSpec(
            label="Read pictures", target="vision", kind="choice", options=("card", "other_card", "processor", "off"),
            option_labels={"card": "On", "other_card": "On, on the other card", "processor": "On, on the processor (slower)",
                           "off": "Off"},
            help="Lets the model look at pictures and video stills in a chat."),
        "kv": SettingSpec(
            label="Memory precision", target="kv", kind="choice", advanced=True,
            option_labels={"fp16": "Full (16-bit)", "fp8": "Compact (8-bit)", "int8": "Compact (8-bit)",
                           "k8v4": "Smaller (8/4-bit)", "q4_0": "Smallest (4-bit)"},
            help="How precisely the conversation is held. Compact fits a longer context in the same memory."),
        "vram_reserve_mib": SettingSpec(
            label="VRAM left free on the card", target="vram_reserve_mib", kind="int", minimum=256, maximum=32768,
            unit="MiB", advanced=True, help="The model fills its card except this amount. Windows needs at least 256 MiB."),
        "peer_reserve_mib": SettingSpec(
            label="VRAM left free on the second card", target="peer_reserve_mib", kind="int", minimum=0, maximum=16384,
            unit="MiB", advanced=True, help="On two cards: raise it when a start says the second card's buffers do not fit."),
        "resident_budget_gib": SettingSpec(
            label="RAM for the model's overflow", target="resident_budget_gib", kind="optional_int", minimum=1,
            maximum=1024, unit="GiB", advanced=True,
            help="Parts of the model that do not fit on the card are kept in RAM; what is left is read from the SSD, "
                 "which is slower. Empty means automatic: what is free when you press Start, up to what the model "
                 "can use. A number holds it there, to leave room for other models."),
        "resident_experts": SettingSpec(
            label="Keep the overflow in RAM", target="resident_experts", kind="bool", advanced=True,
            help="Off reads the overflow from the SSD instead, which is slower but saves RAM."),
        "ram_reserve_mib": SettingSpec(
            label="RAM left for the system", target="ram_reserve_mib", kind="int", minimum=0, maximum=262144, unit="MiB",
            advanced=True, help="0 turns the RAM guard off; only safe when nothing else needs the RAM."),
        "conversation_cache_mib": SettingSpec(
            label="Conversation cache", target="conversation_cache_mib", kind="int", minimum=0, maximum=262144,
            unit="MiB", advanced=True, help="RAM for set-aside conversations, so going back to one is quick. 0 turns it off."),
    }

    def choice_options(self, preset, name):
        if name == "kv":
            return list(preset.kv_options)
        if name == "vision":
            return list(preset.vision_options)
        return super().choice_options(preset, name)

    def gpu_limit(self, preset) -> int:
        return max(len(card_indices(key)) for key in preset.cards)

    def check_gpus(self, preset, gpus) -> list[str]:
        if card_key(gpus) in preset.cards:
            return []
        choices = " or ".join(card_key(card_indices(key)) for key in preset.cards)
        return [f"{preset.name} runs on GPU {choices}."]

    def card(self, preset, gpus) -> CardSetup:
        setup = preset.cards.get(card_key(gpus))
        if setup is None:
            raise ValueError(self.check_gpus(preset, gpus)[0])
        return setup

    def estimate(self, runtime, preset, values, gpus):
        setup = self.card(preset, gpus)
        ram = setup.estimate.ram_gib
        if setup.engine == "basalt":
            budget = values.get("resident_budget_gib")
            ram += budget if isinstance(budget, int) else 0
        if values.get("vision") not in (None, "off"):
            ram += 1  # the picture reader's pinned RAM
        cards = {i: setup.estimate.gpu_min_free_gib[i] for i in gpus if i in setup.estimate.gpu_min_free_gib}
        if values.get("vision") == "other_card" and setup.vision_card is not None:
            cards[setup.vision_card] = cards.get(setup.vision_card, 0) + setup.vision_card_gib
        return ram, cards

    def ram_room(self, runtime, preset, values, gpus, free_ram_gib):
        """Basalt's overflow RAM: the most that fits beside the rest of this start, and what automatic runs with."""
        if "resident_budget_gib" not in values or values.get("resident_experts") is False:
            return {}
        setup = self.card(preset, gpus)
        if setup.engine != "basalt":
            return {}
        rest, _ = self.estimate(runtime, preset, {**values, "resident_budget_gib": None}, gpus)
        fits = None if free_ram_gib is None else max(0, int(free_ram_gib - rest))
        most = setup.resident_budget_max_gib
        automatic = None if fits is None else max(1, min(fits, most) if most else fits)
        return {"resident_budget_gib": {"fits_up_to": fits, "automatic": automatic, "most_useful": most}}

    def reads_pictures(self, preset, values, gpus) -> bool:
        """Whether the model can be sent pictures as it was started. A card run from Strata's own run config reads them
        only if that file loads the picture reader, whatever the "Read pictures" setting says."""
        setup = preset.cards.get(card_key(gpus))
        if setup is not None and setup.engine_config:
            try:
                config = json.loads(Path(setup.engine_config).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            return bool(config.get("vision")) or "--vision" in (config.get("args") or [])
        return values.get("vision") not in (None, "off")

    def chat_sampling(self, preset, gpus) -> dict:
        setup = preset.cards.get(card_key(gpus))
        return dict(setup.sampling) if setup else {}

    def chat_thinking(self, preset, gpus):
        setup = preset.cards.get(card_key(gpus))
        if setup is None:
            return None
        levels = list(setup.thinking_levels)
        default = setup.thinking_default or (levels[-1] if levels else None)
        return {"levels": levels, "default": default, "off": setup.thinking_off and bool(levels)}

    # ----- launch -----------------------------------------------------------------------

    def launch(self, runtime, preset, values, gpus, base_env, launch_dir: Path):
        setup = self.card(preset, gpus)
        env = dict(base_env)
        env.update(setup.env)
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if setup.path_prepend:
            env["PATH"] = os.pathsep.join(setup.path_prepend + [env.get("PATH", "")])
        if setup.engine == "basalt":
            config = self.basalt_config(runtime, setup, values, gpus)
            path = Path(launch_dir) / "basalt-config.json"
            return LaunchSpec(argv=[setup.executable, "serve", "--config", str(path)], env=env, cwd=setup.working_dir,
                              files={"basalt-config.json": json.dumps(config, indent=2)})
        if setup.engine == "omlx":
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            data = setup.data_dir or str(Path(launch_dir) / "omlx-data")  # never ~/.omlx: that is the person's own
            argv = [setup.executable, "serve", "--model-dir", setup.model_dir, "--host", runtime.host,
                    "--port", str(runtime.port), "--base-path", data]
            return LaunchSpec(argv=argv, env=env, cwd=setup.working_dir, files={})
        if setup.engine == "strata_mac" or (setup.engine == "strata" and setup.engine_config):
            config = json.loads(Path(setup.engine_config).read_text(encoding="utf-8"))
            config.update({"port": runtime.port, "log": str(Path(launch_dir) / "engine.log"), "open_browser": False})
            path = Path(launch_dir) / "strata-config.json"
            argv = [setup.python, str(Path(setup.server_dir) / "serve" / "server.py"), "--engine", "strata",
                    "--config", str(path), "--port", str(runtime.port), "--host", runtime.host,
                    "--parallel", "1", "--no-api-key"]
            if setup.engine == "strata":
                config["gpu"] = card_indices(card_key(gpus))[0]
                argv += ["--gpu", card_key(gpus)]
            return LaunchSpec(argv=argv, env=env, cwd=setup.server_dir,
                              files={"strata-config.json": json.dumps(config, indent=2)})
        if setup.engine == "tabbyapi":
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("PYTHONUNBUFFERED", "1")
            env["CUDA_VISIBLE_DEVICES"] = card_key(gpus)  # TabbyAPI numbers the chosen cards from 0, in this order
            config = self.tabby_config(runtime, setup, values, Path(launch_dir))
            path = Path(launch_dir) / "tabby-config.yml"
            return LaunchSpec(argv=[setup.python, str(Path(setup.server_dir) / "main.py"), "--config", str(path)], env=env,
                              cwd=setup.server_dir, files={"tabby-config.yml": json.dumps(config, indent=2)})  # JSON is YAML
        if setup.engine == "mlx":
            env.setdefault("HF_HUB_OFFLINE", "1")  # the model is a folder on this disk; never fetch anything
            env.setdefault("PYTHONUNBUFFERED", "1")
            argv = [setup.python, "-m", "mlx_lm", "server", "--model", setup.model_path, "--host", runtime.host,
                    "--port", str(runtime.port), "--temp", str(setup.sampling.get("temperature", 0.2))]
            if setup.sampling.get("top_p") is not None:
                argv += ["--top-p", str(setup.sampling["top_p"])]
            return LaunchSpec(argv=argv, env=env, cwd=setup.working_dir, files={})
        config = self.strata_config(runtime, setup, values, gpus, Path(launch_dir))
        path = Path(launch_dir) / "strata-config.json"
        server = [str(WORKERS_DIR / "strata_inkling_thinking.py"), setup.server_dir] if setup.inkling_thinking \
            else [str(Path(setup.server_dir) / "serve" / "server.py")]
        argv = [setup.python, *server, "--engine", "strata",
                "--config", str(path), "--port", str(runtime.port), "--host", runtime.host,
                "--gpu", card_key(gpus), "--parallel", "1", "--no-api-key", "--tokenizer", setup.tokenizer]
        return LaunchSpec(argv=argv, env=env, cwd=setup.server_dir,
                          files={"strata-config.json": json.dumps(config, indent=2)})

    @staticmethod
    def basalt_config(runtime, setup: CardSetup, values: dict, gpus) -> dict:
        entry = {"alias": setup.alias, "model": setup.model_path, "gpu": card_key(gpus)}
        entry.update(setup.fixed)
        for key, value in values.items():
            if value is None:
                continue
            if key == "vision":
                entry["vision"] = str(setup.vision_card) if value == "other_card" and setup.vision_card is not None \
                    else BASALT_VISION.get(value, "off")
            elif key == "kv":
                entry["kv"] = BASALT_KV.get(value, value)
            elif key in BASALT_KEYS:
                entry[BASALT_KEYS[key]] = value
        return {"version": 2, "server": {"host": runtime.host, "port": runtime.port}, "models": [entry]}

    @staticmethod
    def tabby_config(runtime, setup: CardSetup, values: dict, launch_dir: Path) -> dict:
        """TabbyAPI's config: the OpenAI API on the runtime's port with no key (it listens on this computer only), the build to
        load at start, its thinking and tool-call parsing found from the model's template, and the settings the person chose."""
        model = {"model_dir": setup.model_dir, "model_name": setup.model_name, "reasoning": True, "tool_format": "auto",
                 "vision": values.get("vision") not in (None, "off")}
        if values.get("max_context"):
            size = int(values["max_context"]) // 256 * 256
            model.update({"max_seq_len": size, "cache_size": size})
        if values.get("kv") in TABBY_CACHE:
            model["cache_mode"] = TABBY_CACHE[values["kv"]]
        if "gpu_split" in setup.model_options:
            model["gpu_split_auto"] = False
        model.update(setup.model_options)
        return {"network": {"host": runtime.host, "port": runtime.port, "disable_auth": True, "api_servers": ["OAI"]},
                "logging": {"log_prompt": False, "log_generation_params": False, "log_requests": False},
                "model": model}

    @staticmethod
    def strata_config(runtime, setup: CardSetup, values: dict, gpus, launch_dir: Path) -> dict:
        args = ["--native", setup.pack]
        if values.get("max_context"):
            args += ["--max-context", str(values["max_context"])]
        if values.get("vision") not in (None, "off") and setup.vision_pack:
            args += ["--vision", setup.vision_pack]
        if values.get("kv"):
            args += ["--kv", str(values["kv"])]
        if values.get("vram_reserve_mib") is not None:
            args += ["--vram-reserve-mib", str(values["vram_reserve_mib"])]
        if setup.drafter:
            args += ["--draft", setup.drafter]
        config = {"exe": setup.component, "args": args, "cwd": setup.server_dir, "tokenizer": setup.tokenizer,
                  "model_name": setup.model_name, "arch": setup.arch, "log": str(launch_dir / "engine.log"),
                  "lib_dirs": [], "port": runtime.port, "parallel": 1, "gpu": card_indices(card_key(gpus))[0],
                  "drafting": setup.drafter or "off"}
        if setup.conversation_cache_gb is not None:
            config["conversation_cache_gb"] = setup.conversation_cache_gb
        return config

    # ----- readiness ----------------------------------------------------------------------

    def probe(self, runtime):
        """Basalt lists its models with a status; Strata's /health says whether the model is loaded."""
        base = f"http://127.0.0.1:{runtime.port}"
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as response:
                health = json.loads(response.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, ValueError):
            health = None
        if isinstance(health, dict) and health.get("service") == "strata":
            return "loaded" if health.get("loaded") is True else "loading"
        if any(card.engine == "tabbyapi" for preset in runtime.presets.values() for card in preset.cards.values()):
            # TabbyAPI answers /health while it loads; /v1/model names the build once it is loaded.
            try:
                with urllib.request.urlopen(base + "/v1/model", timeout=3) as response:
                    loaded = json.loads(response.read().decode("utf-8", errors="replace"))
                return "loaded" if isinstance(loaded, dict) and loaded.get("id") else "loading"
            except urllib.error.HTTPError:
                return "loading"
            except (urllib.error.URLError, OSError, ValueError):
                return "loading" if health is not None else None
        try:
            with urllib.request.urlopen(base + "/v1/models", timeout=3) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, OSError, ValueError):
            return None
        statuses = set()
        for item in payload.get("data", []) if isinstance(payload, dict) else []:
            for key in ("status", "state"):
                value = item.get(key) if isinstance(item, dict) else None
                if isinstance(value, dict):
                    value = value.get("value")
                if isinstance(value, str):
                    statuses.add(value)
        if "loaded" in statuses:
            return "loaded"
        if "failed" in statuses:
            return "failed"
        # mlx-lm's server loads its model before it listens; oMLX lists its models at once and loads on the first
        # request. Neither reports a status: an answer means the server is ready.
        if payload.get("data") and any(card.engine in ("mlx", "omlx") for preset in runtime.presets.values()
                                       for card in preset.cards.values()):
            return "loaded"
        return "loading"
