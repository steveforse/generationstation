"""TextModelBroker: worker jobs that ask for a text model get one; a model started for them is stopped afterwards."""
import time
from types import SimpleNamespace

import pytest

from generationstation import text_models
from generationstation.text_models import TextModelBroker


class Plugin:
    def __init__(self, chat=False, asks=False):
        self.chats, self.text_model_jobs, self.records = chat, asks, {}

    def job_status(self, runtime, job_id):
        return self.records.get(job_id)

    def chat_sampling(self, preset, gpus):
        return {"temperature": 1.0} if gpus == [1] else {}


class Catalog:
    def __init__(self):
        preset = SimpleNamespace(gpus=[0])
        self.runtimes = {
            "meeting": SimpleNamespace(name="Meeting notes", port=8230, default_text_model="flash_next",
                                       no_correction_models=["inkling2"], presets={}, default_preset=None),
            "flash_next": SimpleNamespace(name="Qwen3.8 Flash-Next", port=8162, presets={"main": preset}, default_preset="main"),
            "inkling2": SimpleNamespace(name="Inkling 2 Mini", port=8161, presets={"main": preset}, default_preset="main"),
        }
        self.plugins = {"meeting": Plugin(asks=True), "flash_next": Plugin(chat=True), "inkling2": Plugin(chat=True)}

    def plugin(self, model_id):
        return self.plugins[model_id]


class Store:
    def __init__(self, states, jobs):
        self.states, self.jobs, self.launches = states, jobs, {}

    def runtime_states(self):
        return {k: {"state": v} for k, v in self.states.items()}

    def list_jobs(self, model_id, limit):
        return [j for j in self.jobs if j["model_id"] == model_id]

    def latest_launches(self):
        return self.launches


class Tools:
    """HostTools stand-in: starts succeed unless refused; the card names follow the desktop's."""
    def __init__(self, store, refuse=()):
        self.store, self.refuse, self.calls = store, set(refuse), []

    def snapshot(self):
        return {}

    def _cards(self, host):
        return {0: {"name": "NVIDIA GeForce RTX 5090"}, 1: {"name": "NVIDIA GeForce RTX 4080"}}

    def start(self, args):
        self.calls.append(("start", args))
        if args.get("card") in self.refuse or args["model_id"] in self.refuse:
            return {"text": "Not started: it would not fit.", "note": "won't fit"}
        self.store.states[args["model_id"]] = "ready"
        self.store.launches[args["model_id"]] = {"launch": {"preset": "main", "gpus": [0] if args.get("card") == "RTX 5090" else [0, 1]}}
        return {"text": "running", "note": "started"}

    def stop(self, args):
        self.calls.append(("stop", args))
        self.store.states[args["model_id"]] = "unloaded"
        return {"text": "stopped", "note": f"Stopped {args['model_id']}"}


@pytest.fixture
def posted(monkeypatch):
    sent = []
    monkeypatch.setattr(text_models, "_post", lambda port, job_id, value, name="text_model": sent.append((port, job_id, value)) or (200, {}))
    return sent


def broker_for(states, request, refuse=()):
    catalog = Catalog()
    store = Store(states, [{"id": "job-1", "model_id": "meeting", "status": "running"}])
    catalog.plugins["meeting"].records["job-1"] = {"status": "running", "details": {"needs": {"text_model": request}}}
    tools = Tools(store, refuse)
    broker = TextModelBroker(store, catalog, tools, chat=None, log=lambda *_: None)
    return broker, catalog, store, tools


def settle(broker):
    broker.tick()
    deadline = time.time() + 5
    while broker.handling and time.time() < deadline:
        time.sleep(0.02)


def test_a_running_text_model_is_handed_over_without_starting_anything(posted):
    broker, catalog, store, tools = broker_for({"meeting": "ready", "inkling2": "ready"}, {"model": "auto", "gpu": 1})
    store.launches["inkling2"] = {"launch": {"preset": "main", "gpus": [1]}}
    settle(broker)
    port, job_id, value = posted[0]
    assert (port, job_id) == (8230, "job-1") and tools.calls == []
    assert value["base_url"] == "http://127.0.0.1:8161" and value["model_id"] == "inkling2"
    assert value["can_correct"] is False and value["sampling"] == {"temperature": 1.0}


def test_none_running_starts_the_default_on_the_jobs_card_then_stops_it_when_the_job_ends(posted):
    broker, catalog, store, tools = broker_for({"meeting": "ready"}, {"model": "auto", "gpu": 0})
    settle(broker)
    assert tools.calls == [("start", {"model_id": "flash_next", "card": "RTX 5090"})]
    assert posted[0][2]["base_url"] == "http://127.0.0.1:8162" and posted[0][2]["can_correct"] is True
    catalog.plugins["meeting"].records["job-1"] = {"status": "running", "details": {}}
    settle(broker)
    assert ("stop", {"model_id": "flash_next"}) not in tools.calls  # still in use by the running job
    catalog.plugins["meeting"].records["job-1"] = {"status": "done", "details": {}}
    settle(broker)
    assert tools.calls[-1] == ("stop", {"model_id": "flash_next"}) and store.states["flash_next"] == "unloaded"


def test_a_model_that_does_not_fit_the_jobs_card_tries_its_usual_cards(posted):
    broker, catalog, store, tools = broker_for({"meeting": "ready"}, {"model": "flash_next", "gpu": 1}, refuse={"RTX 4080"})
    settle(broker)
    assert [c[1] for c in tools.calls] == [{"model_id": "flash_next", "card": "RTX 4080"}, {"model_id": "flash_next"}]
    assert posted[0][2]["model_id"] == "flash_next"


def test_a_refused_start_answers_the_job_with_the_reason(posted):
    broker, catalog, store, tools = broker_for({"meeting": "ready"}, {"model": "flash_next", "gpu": 0}, refuse={"flash_next"})
    settle(broker)
    assert posted[0][2] == {"error": "it would not fit."}
    assert broker.started == {}


def test_an_unknown_model_is_refused_and_a_model_already_running_is_never_stopped(posted):
    broker, catalog, store, tools = broker_for({"meeting": "ready", "flash_next": "ready"}, {"model": "nope"})
    settle(broker)
    assert posted[0][2] == {"error": "There is no text model 'nope'."}
    catalog.plugins["meeting"].records["job-1"] = {"status": "running", "details": {"needs": {"text_model": {"model": "flash_next"}}}}
    settle(broker)
    catalog.plugins["meeting"].records["job-1"] = {"status": "done", "details": {}}
    settle(broker)
    assert tools.calls == []  # it was running before the job asked; the broker leaves it alone


class Providers:
    """The hosted-model side of the chat: which models are offered and whether their provider may receive meetings."""
    def __init__(self, allowed=("gateway",), offered=("gateway:haiku", "other:gpt")):
        self.allowed, self.offered = set(allowed), list(offered)

    def hosted_ids(self):
        return self.offered

    def meeting_ids(self):
        return [key for key in self.offered if key.partition(":")[0] in self.allowed]

    def meetings_allowed(self, key):
        return key.partition(":")[0] in self.allowed

    def target(self, key):
        if key not in self.offered:
            return None
        provider, _, model = key.partition(":")
        return SimpleNamespace(provider_name=provider.title(), model=model, url=f"https://{provider}.example/v1/chat/completions",
                               headers=lambda: {"Authorization": "Bearer secret"})


def with_fallbacks(catalog, providers=None, fallbacks=("inkling2",)):
    catalog.runtimes["meeting"].text_model_fallbacks = list(fallbacks)
    return SimpleNamespace(providers=providers, _served_model=lambda runtime: "served")


def test_auto_tries_the_next_local_model_when_the_default_does_not_fit(posted):
    broker, catalog, _store, tools = broker_for({"meeting": "ready"}, {"model": "auto", "gpu": 0}, refuse={"flash_next"})
    broker.chat = with_fallbacks(catalog)
    settle(broker)
    assert list(dict.fromkeys(c[1]["model_id"] for c in tools.calls)) == ["flash_next", "inkling2"]
    assert posted[0][2]["model_id"] == "inkling2" and posted[0][2]["base_url"] == "http://127.0.0.1:8161"
    assert "inkling2" in broker.started and "flash_next" not in broker.started


def test_auto_falls_back_to_a_hosted_model_only_of_a_provider_allowed_to_receive_meetings(posted):
    broker, catalog, _store, _tools = broker_for({"meeting": "ready"}, {"model": "auto", "gpu": 0}, refuse={"flash_next", "inkling2"})
    broker.chat = with_fallbacks(catalog, Providers())
    settle(broker)
    value = posted[0][2]
    assert value["model_id"] == "gateway:haiku" and value["hosted"] is True and value["model"] == "haiku"
    assert value["url"] == "https://gateway.example/v1/chat/completions" and value["headers"] == {"Authorization": "Bearer secret"}
    assert broker.started == {}  # nothing local was started, so nothing is stopped later


def test_with_no_allowed_provider_the_error_says_why_for_every_model(posted):
    broker, catalog, _store, _tools = broker_for({"meeting": "ready"}, {"model": "auto", "gpu": 0}, refuse={"flash_next", "inkling2"})
    broker.chat = with_fallbacks(catalog, Providers(allowed=()))
    settle(broker)
    error = posted[0][2]["error"]
    assert "No text model could be started for the notes." in error
    assert "Qwen3.8 Flash-Next: it would not fit." in error and "Inkling 2 Mini: it would not fit." in error
    assert "No hosted provider is allowed to receive meetings" in error


def test_a_hosted_model_that_is_named_is_used_only_if_its_provider_is_allowed(posted):
    broker, catalog, _store, tools = broker_for({"meeting": "ready"}, {"model": "other:gpt", "gpu": 0})
    broker.chat = with_fallbacks(catalog, Providers())
    settle(broker)
    assert "Other is not allowed to receive meetings" in posted[0][2]["error"] and tools.calls == []
    broker, catalog, _store, tools = broker_for({"meeting": "ready"}, {"model": "gateway:haiku", "gpu": 0})
    posted.clear()
    broker.chat = with_fallbacks(catalog, Providers())
    settle(broker)
    assert posted[0][2]["model_id"] == "gateway:haiku" and tools.calls == []


def test_a_model_named_never_falls_back(posted):
    broker, catalog, _store, tools = broker_for({"meeting": "ready"}, {"model": "flash_next", "gpu": 0}, refuse={"flash_next"})
    broker.chat = with_fallbacks(catalog, Providers())
    settle(broker)
    assert posted[0][2] == {"error": "it would not fit."} and {c[1]["model_id"] for c in tools.calls} == {"flash_next"}
