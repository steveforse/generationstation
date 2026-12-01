"""Hosted chat models: an OpenAI-compatible gateway (OpenRouter, OpenAI, Groq, Together AI or a LiteLLM server, for example) that the chat can use next to the local models.

A provider is set up in the runtimes file under "providers" and is optional. Its models are not started or stopped and use no memory
on this computer; they are listed from the gateway's `/v1/models` and the person chooses which of them
the chat offers. The token is never kept here: `api_key_env` names the environment variable that holds it, read when a request is made,
so it must be set where the backend is started.

A hosted model is addressed as "<provider id>:<model id>" wherever a local model's id would be (a conversation's model, the chat's picker).
"""
import fnmatch
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import opencode_shim

PROVIDER_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
CACHE_SECONDS = 300
ERROR_SECONDS = 30  # a failed lookup is tried again soon
MAX_SELECTED = 200
# What the chat offers for thinking on a hosted model: a level is sent as `reasoning_effort`, "off" sends nothing.
THINKING = {"levels": ["low", "medium", "high"], "default": "low", "off": True}
# Sent on every request to a provider: some sit behind Cloudflare, which refuses Python's default "Python-urllib" agent (error 1010, Groq).
USER_AGENT = "GenerationStation/1.0"


LOOPBACK_HOSTS = ("127.0.0.1", "localhost")


class Launcher(BaseModel):
    """A tool that serves the provider (only the OpenCode shim so far), at a host name or IP address and a port. It may run on this
    computer or another one; the host starts and stops it (Start and Stop on the Host settings page) only when it is on this computer
    (127.0.0.1 or localhost). It is never started by using a model: a provider that cannot be reached offers no models to the chat."""
    model_config = ConfigDict(extra="ignore")  # older saved settings had start_when_used
    kind: Literal["opencode-shim"]
    host: str = Field(default="127.0.0.1", min_length=1, max_length=253, pattern=r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$")
    port: int = Field(default=opencode_shim.DEFAULT_PORT, ge=1024, le=65535)

    @property
    def local(self):
        return self.host in LOOPBACK_HOSTS


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=60)
    # Either a gateway: its address (its OpenAI-style API is at <base_url>/v1) and the environment variable that holds its token;
    # or a local tool (`launcher`), whose address is derived from the launcher and which needs no token.
    launcher: Launcher | None = None
    base_url: str | None = None
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    # Glob patterns of model ids that are on until the person chooses otherwise (for example "claude-*-5-5").
    include: list[str] = Field(default_factory=list)
    # Whether meeting notes may send a meeting's transcript to this provider (as the fallback when no local model fits, or when it is
    # chosen). Off until the person allows it, since a transcript is what was said in a real meeting.
    meetings: bool = False

    @model_validator(mode="after")
    def complete(self):
        if self.launcher:
            self.base_url = f"http://{self.launcher.host}:{self.launcher.port}"
            return self
        if not (self.base_url and self.api_key_env):
            raise ValueError("a provider needs base_url and api_key_env")
        return self


def launcher_action(launcher, action):
    """(ok, message) for starting or stopping a provider's local tool (`launcher` as a dict or a Launcher); `action` is "start" or "stop"."""
    try:
        parsed = launcher if isinstance(launcher, Launcher) else Launcher(**(launcher or {}))
    except (ValueError, TypeError) as exc:
        problems = exc.errors() if hasattr(exc, "errors") else []
        return False, problems[0]["msg"].removeprefix("Value error, ") if problems else str(exc)
    if not parsed.local:
        return False, f"The shim at {parsed.host}:{parsed.port} is on another computer: start and stop it there."
    if action == "start":
        return opencode_shim.ensure_running(parsed.host, parsed.port)
    return opencode_shim.stop(parsed.host, parsed.port)


def launcher_status(launcher):
    """(running, message) for a provider's local tool."""
    try:
        parsed = launcher if isinstance(launcher, Launcher) else Launcher(**(launcher or {}))
    except (ValueError, TypeError) as exc:
        problems = exc.errors() if hasattr(exc, "errors") else []
        return False, problems[0]["msg"].removeprefix("Value error, ") if problems else str(exc)
    return opencode_shim.status(parsed.host, parsed.port)


class EnvFileEnviron:
    """Where a token's variable is looked up: the process environment, then the host's .env file (read each time, so a change to the
    file needs no restart). Only `get` is used."""

    def __init__(self, env_file=None, environ=None):
        self.env_file, self.environ = Path(env_file) if env_file else None, os.environ if environ is None else environ

    def get(self, name, default=None):
        if self.environ.get(name):
            return self.environ.get(name)
        if self.env_file and self.env_file.is_file():
            try:
                return dotenv_values(self.env_file).get(name) or default
            except OSError:
                return default
        return default


def is_free(item):
    """True when a listed model costs nothing (an id ending in ":free", as OpenRouter marks them, or a zero prompt and completion price),
    False when its price is listed and not zero, None when the provider lists no price."""
    if item.get("id", "").endswith(":free"):
        return True
    pricing = item.get("pricing")
    if not isinstance(pricing, dict) or "prompt" not in pricing or "completion" not in pricing:
        return None
    try:
        return float(pricing["prompt"]) == 0 and float(pricing["completion"]) == 0
    except (TypeError, ValueError):
        return None


# What a hosted model gives back, as the pages that use it name it: the Chat (text), the Transcription page and the Speech page.
OUTPUTS = ("text", "transcription", "speech")
# LiteLLM's model "mode" for each of them.
LITELLM_MODES = {"chat": "text", "completion": "text", "responses": "text", "audio_transcription": "transcription", "audio_speech": "speech"}


def output_of(item):
    """"text", "transcription" or "speech" for a listed model, or None for one nothing here can use (pictures, embeddings, audio
    that only comes out of a chat reply). What the gateway says decides: Groq's and OpenRouter's output modalities, LiteLLM's mode.
    A model it says nothing about is taken by its name (OpenAI's whisper-1 and tts-1), else as a chat model."""
    if item.get("mode") is not None:
        return LITELLM_MODES.get(item.get("mode"))
    architecture = item.get("architecture") if isinstance(item.get("architecture"), dict) else {}
    outputs = item.get("output_modalities", architecture.get("output_modalities"))
    if isinstance(outputs, list):
        return "text" if "text" in outputs else "transcription" if "transcription" in outputs else "speech" if "speech" in outputs else None
    name = str(item.get("id", "")).lower().rsplit("/", 1)[-1]
    if name.startswith("whisper") or "transcribe" in name:
        return "transcription"
    if name.startswith("tts") or "-tts" in name:
        return "speech"
    if name.startswith(("dall-e", "gpt-image", "text-embedding", "omni-moderation", "text-moderation")):
        return None
    return "text"


def provider_slug(name):
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:32].strip("-")
    return slug if PROVIDER_ID.fullmatch(slug or "") else "provider"


class HostedTarget:
    """Where to send one hosted model's chat requests."""

    def __init__(self, provider_id, provider_name, model, url, key_env, environ):
        self.provider_id, self.provider_name, self.model, self.url, self.key_env, self.environ = provider_id, provider_name, model, url, key_env, environ
        self.name = model

    def headers(self):
        if not self.key_env:
            return {"User-Agent": USER_AGENT}
        key = self.environ.get(self.key_env, "")
        if not key:
            raise RuntimeError(f"{self.provider_name} needs the environment variable {self.key_env} where the backend is started.")
        return {"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}


class ProviderRegistry:
    def __init__(self, configs, state_file, opener=None, environ=None, saved=None, save=None):
        # `configs` are the providers of the runtimes file; `saved` and `save` read and write the ones set up on the Host settings page
        # (a dict of id -> config fields), which take the place of a file provider with the same id.
        self.file_configs = {key: value for key, value in (configs or {}).items()}
        self._saved, self._save = saved or dict, save
        self.state_file = Path(state_file)
        self.opener = opener or urllib.request.urlopen
        self.environ = environ if environ is not None else os.environ
        self.lock = threading.Lock()
        self.cache: dict[str, tuple[float, list[dict], str | None]] = {}
        self.outputs: dict[str, dict[str, str]] = {}  # provider -> model -> what it gives back, from the last lookup that worked

    # ----- settings -----------------------------------------------------------------------------

    @property
    def configs(self):
        out = dict(self.file_configs)
        for key, fields in (self._saved() or {}).items():
            try:
                out[key] = ProviderConfig(**{name: value for name, value in fields.items() if name in ProviderConfig.model_fields})
            except (ValueError, TypeError):
                continue
        return out

    def configured(self):
        """The providers as set up, with where each came from ("settings" can be edited, "file" is the runtimes file's)."""
        saved = set((self._saved() or {}).keys())
        return [{"id": key, "origin": "settings" if key in saved else "file", **config.model_dump(exclude={"include"}, exclude_none=True)} for key, config in self.configs.items()]

    def set_configs(self, items):
        """Replace the providers set up on the Host settings page. Raises ValueError saying what is wrong."""
        if not isinstance(items, list) or len(items) > 10:
            raise ValueError("Give a list of up to 10 providers.")
        out = {}
        for item in items:
            if not isinstance(item, dict):
                raise ValueError("Each provider needs a name and an address.")  # noqa: TRY004
            fields = {key: value for key, value in item.items() if key in ProviderConfig.model_fields and key != "include" and value not in (None, "")}
            try:
                config = ProviderConfig(**fields)
            except ValueError as exc:
                problems = exc.errors() if hasattr(exc, "errors") else []
                raise ValueError((problems[0]["msg"].removeprefix("Value error, ") if problems else str(exc)) + f" ({fields.get('name', 'a provider')})") from exc
            key = item.get("id") or provider_slug(config.name)
            if not isinstance(key, str) or not PROVIDER_ID.fullmatch(key):
                raise ValueError(f"{config.name} has an invalid id.")
            if key in out:
                raise ValueError(f"Two providers are called {config.name}.")
            out[key] = config.model_dump(exclude={"include"}, exclude_none=True)
        if self._save is None:
            raise ValueError("Providers cannot be saved on this host.")
        self._save(out)
        with self.lock:
            self.cache.clear()
        return self.configured()

    def test(self, item):
        """Try one provider (as typed, not saved): (ok, message) in plain words."""
        try:
            config = ProviderConfig(**{key: value for key, value in (item or {}).items() if key in ProviderConfig.model_fields and key != "include" and value not in (None, "")})
        except ValueError as exc:
            problems = exc.errors() if hasattr(exc, "errors") else []
            return False, problems[0]["msg"].removeprefix("Value error, ") if problems else str(exc)
        if config.launcher and config.launcher.local:
            ok, message = launcher_action(config.launcher, "start")
            if not ok:
                return False, message
        models, error = self._list(config)
        if error:
            return False, error
        if not models:
            return False, "It answered, but lists no models this app can use."
        chats = [item for item in models if item["output"] == "text"]
        others = len(models) - len(chats)
        return True, (f"Works: {len(chats)} chat models" + (f", such as {', '.join(item['id'] for item in chats[:3])}" if chats else "")
                      + (f", and {others} for transcription or speech" if others else "") + ".")

    def _resolve(self, provider_id):
        return self._resolve_config(self.configs[provider_id])

    def _resolve_config(self, config):
        """(base_url, key_env) of a provider."""
        return config.base_url.rstrip("/"), config.api_key_env

    @staticmethod
    def _api(base):
        return base if base.endswith("/v1") else base + "/v1"

    def _selection(self):
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    # ----- models -------------------------------------------------------------------------------

    def models(self, provider_id, refresh=False):
        """([{id, name}], error) for a provider, from its cache unless it is older than five minutes or `refresh`."""
        with self.lock:
            cached = self.cache.get(provider_id)
        if cached and not refresh and time.time() - cached[0] < (ERROR_SECONDS if cached[2] else CACHE_SECONDS):
            return cached[1], cached[2]
        if provider_id not in self.configs:
            return [], "That provider is not set up."
        models, error = self._list(self.configs[provider_id])
        with self.lock:
            self.cache[provider_id] = (time.time(), models, error)
            if not error:
                self.outputs[provider_id] = {item["id"]: item["output"] for item in models}
        return models, error

    def _list(self, config):
        """([{id, name}], error) straight from the gateway."""
        models, error = [], None
        try:
            base, key_env = self._resolve_config(config)
            request = urllib.request.Request(self._api(base) + "/models", headers={**self._auth(key_env), "User-Agent": USER_AGENT})
            with self.opener(request, timeout=15) as response:
                payload = json.loads(response.read().decode("utf-8", errors="replace"))
            listed = ((item, output_of(item)) for item in payload.get("data") or [] if isinstance(item, dict) and isinstance(item.get("id"), str))
            models = sorted(({"id": item["id"], "name": item["id"], "free": is_free(item), "output": output} for item, output in listed if output),
                            key=lambda item: item["id"])
        except ValueError as exc:
            error = str(exc)
        except urllib.error.HTTPError as exc:
            error = f"The gateway answered {exc.code}." + (" Check the token." if exc.code in (401, 403) else "")
        except (urllib.error.URLError, OSError, KeyError, AttributeError):
            error = ("The OpenCode shim is not running. Start it on the Host settings page." if config.launcher and config.launcher.local
                     else "The OpenCode shim could not be reached." if config.launcher else "The gateway could not be reached.")
        except RuntimeError as exc:
            error = str(exc)
        return models, error

    def _auth(self, key_env):
        if not key_env:
            return {}
        key = self.environ.get(key_env, "")
        if not key:
            raise RuntimeError(f"The environment variable {key_env} is not set where the backend is started.")
        return {"Authorization": f"Bearer {key}"}

    def enabled(self, provider_id, fetch=False):
        """The model ids the chat offers for a provider: the person's choice, else the models matching `include` (looked up if `fetch`)."""
        saved = self._selection().get(provider_id)
        if isinstance(saved, list):
            return [item for item in saved if isinstance(item, str)]
        config = self.configs[provider_id]
        if not config.include:
            return []
        cached = self.cache.get(provider_id)
        models = cached[1] if cached else (self.models(provider_id)[0] if fetch else [])
        return [item["id"] for item in models if any(fnmatch.fnmatchcase(item["id"], pattern) for pattern in config.include)]

    def set_enabled(self, provider_id, ids):
        models, _ = self.models(provider_id)
        known = {item["id"] for item in models}
        if not isinstance(ids, list) or len(ids) > MAX_SELECTED or any(not isinstance(item, str) for item in ids):
            raise ValueError("Choose a list of model ids.")
        unknown = [item for item in ids if known and item not in known]
        if unknown:
            raise ValueError(f"The gateway does not list {', '.join(unknown[:3])}.")
        with self.lock:
            data = self._selection()
            data[provider_id] = sorted(set(ids))
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            temp = self.state_file.with_suffix(".tmp")
            temp.write_text(json.dumps(data, indent=1), encoding="utf-8")
            temp.replace(self.state_file)

    # ----- what the API and the chat use ----------------------------------------------------------

    def describe(self, refresh=False):
        out = []
        for provider_id, config in self.configs.items():
            models, error = self.models(provider_id, refresh)
            on = set(self.enabled(provider_id, fetch=True))
            base, key_env = self._resolve(provider_id)
            out.append({"id": provider_id, "name": config.name, "address": base, "token_variable": key_env,
                        "token_set": bool(self.environ.get(key_env or "")), "error": error, "meetings": config.meetings,
                        "launcher": config.launcher.model_dump() if config.launcher else None,
                        "models": [{"id": item["id"], "name": item["name"], "free": item.get("free"), "output": item.get("output", "text"), "enabled": item["id"] in on} for item in models]
                        + [{"id": item, "name": item, "free": None, "output": "text", "enabled": True} for item in sorted(on - {m["id"] for m in models})]})
        return out

    def hosted_ids(self):
        """"<provider>:<model>" for every model the chat offers: the chosen ones of each provider whose last lookup worked. A provider that
        cannot be reached offers nothing until it answers again (a failed lookup is retried after 30 seconds, a good one kept for five minutes)."""
        return [f"{provider_id}:{model}" for provider_id, model in self._offered() if self.output(provider_id, model) == "text"]

    def meeting_ids(self):
        """The hosted chat models meeting notes may use: those the chat offers, of providers the person allowed to receive meetings."""
        return [key for key in self.hosted_ids() if self.configs[key.partition(":")[0]].meetings]

    def meetings_allowed(self, key):
        """Whether the provider of a hosted model id (or a provider id) may receive meeting content."""
        config = self.configs.get((key or "").partition(":")[0])
        return bool(config and config.meetings)

    def _offered(self):
        """(provider, model) for every ticked model of each provider whose last lookup worked."""
        return [(provider_id, model) for provider_id in self.configs if not self.models(provider_id)[1] for model in self.enabled(provider_id, fetch=True)]

    def output(self, provider_id, model):
        """What a provider's model gives back, from its last lookup that worked; a ticked model it does not list counts as a chat model."""
        self.models(provider_id)
        with self.lock:
            return self.outputs.get(provider_id, {}).get(model, "text")

    def media(self):
        """[(provider, model, "transcription" | "speech")] for the ticked models the Transcription and Speech pages offer, from the providers
        that answer, like hosted_ids for the chat."""
        return [(provider_id, model, output) for provider_id, model in self._offered() if (output := self.output(provider_id, model)) != "text"]

    def endpoint(self, provider_id, model):
        """(provider name, API base ending in /v1, token variable, environ) for a ticked model of a configured provider, or None. It does not
        ask the provider whether it answers, so a job already started can finish when the provider's next lookup fails."""
        if provider_id not in self.configs or model not in self.enabled(provider_id):
            return None
        base, key_env = self._resolve(provider_id)
        return self.configs[provider_id].name, self._api(base), key_env, self.environ

    def target(self, key):
        """The HostedTarget of an offered hosted model, or None."""
        provider_id, _, model = (key or "").partition(":")
        if provider_id not in self.configs or model not in self.enabled(provider_id, fetch=True) or self.output(provider_id, model) != "text":
            return None
        try:
            base, key_env = self._resolve(provider_id)
        except ValueError:
            return None
        return HostedTarget(provider_id, self.configs[provider_id].name, model, self._api(base) + "/chat/completions", key_env, self.environ)

    def forget(self):
        """Drop the cached model lists, so the next lookup asks each provider again (after its shim is started or stopped)."""
        with self.lock:
            self.cache.clear()
