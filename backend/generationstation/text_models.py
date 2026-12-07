"""Text models for worker jobs that ask for one (plugins with `text_model_jobs`, such as meeting notes).

A worker job calls job.need("text_model", {"model": "auto" | <model id>, "gpu": <its card>}) and waits. The broker
notices the request (it polls those jobs in the background, so nobody has to watch the page), picks the model, starts
it through the host's own start path (capacity checks, admission, the same waiting as the chat's start_model tool)
unless it is already running, and answers with its address. A model the broker started is stopped again when no job
that asked for it is still running, so a one-card flow (speech, then text) leaves the card as it found it.
"""
import threading
import time

from .chat_tools import short

TERMINAL = {"done", "failed", "cancelled"}


class TextModelBroker:
    # What this broker answers: the name a job asks with (job.need(NEED, ...)), the plugin flag that says its jobs may ask,
    # and the word for its log lines. The picture broker (picture_models.py) reuses the rest.
    NEED = "text_model"
    FLAG = "text_model_jobs"
    LABEL = "text models"

    def __init__(self, store, catalog, host_tools, chat=None, interval=3.0, log=print):
        self.store, self.catalog, self.host_tools, self.chat = store, catalog, host_tools, chat
        self.interval, self.log = interval, log
        self.handling: set[str] = set()          # job ids being answered now
        self.started: dict[str, set[str]] = {}   # model id -> job ids it was started for
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    def start(self):
        threading.Thread(target=self._loop, name=f"{self.NEED}-broker", daemon=True).start()

    def close(self):
        self.stopped.set()

    def _loop(self):
        while not self.stopped.wait(self.interval):
            try:
                self.tick()
            except Exception as exc:  # noqa: BLE001 - the loop must keep running
                self.log(f"[{self.LABEL}] {type(exc).__name__}: {exc}")

    # ----- one pass ---------------------------------------------------------------------------------

    def tick(self):
        states = self.store.runtime_states()
        live = set()
        for model_id, runtime in self.catalog.runtimes.items():
            plugin = self.catalog.plugin(model_id)
            if not getattr(plugin, self.FLAG, False) or (states.get(model_id) or {}).get("state") != "ready":
                continue
            for job in self.store.list_jobs(model_id, 50):
                if job["status"] in TERMINAL:
                    continue
                record = plugin.job_status(runtime, job["id"]) or {}
                if record.get("status") in TERMINAL:
                    continue
                live.add(job["id"])
                request = ((record.get("details") or {}).get("needs") or {}).get(self.NEED)
                if request is None:
                    continue
                with self.lock:
                    if job["id"] in self.handling:
                        continue
                    self.handling.add(job["id"])
                threading.Thread(target=self._answer, args=(model_id, runtime, plugin, job["id"], request),
                                 name=f"{self.NEED}-{job['id'][:8]}", daemon=True).start()
        self._release(live)

    def _release(self, live):
        """Stop each model the broker started once no job it was started for is still running. Nothing is stopped while a
        request is being answered: the answer may hand over one of these models to a job that is not yet counted among its
        holders (a queued job asking as the one before it ends); the next pass stops it if it is still unused."""
        with self.lock:
            if self.handling:
                return
            done = [m for m, jobs in self.started.items() if not (jobs & live)]
        for model_id in done:
            if self._chatting(model_id):
                continue  # someone is chatting with it now; leave it running
            result = self.host_tools.stop({"model_id": model_id})
            self.log(f"[{self.LABEL}] {result.get('note')}")
            with self.lock:
                self.started.pop(model_id, None)

    def _chatting(self, model_id):
        """Whether a chat is answering on this model right now."""
        if self.chat is None:
            return False
        for conversation_id in list(getattr(self.chat, "turns", {})):
            try:
                if self.chat._conversation(conversation_id).get("model_id") == model_id:
                    return True
            except Exception:  # noqa: BLE001, S112 - a conversation deleted meanwhile
                continue
        return False

    # ----- answering a job ----------------------------------------------------------------------------

    def _answer(self, owner_id, owner, plugin, job_id, request):
        try:
            value = self._provide(owner, job_id, request if isinstance(request, dict) else {})
        except Exception as exc:  # noqa: BLE001 - the job gets the reason instead of waiting forever
            value = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            status, body = _post(owner.port, job_id, value, self.NEED)
            if status != 200:
                self.log(f"[{self.LABEL}] job {job_id[:8]} did not take the answer ({status}: {body})")
        finally:
            with self.lock:
                self.handling.discard(job_id)

    def _provide(self, owner, job_id, request):
        """The model a job gets. "auto": a running text model; else the owner's default; else the next of its fallbacks that the
        host will start; else a hosted model of a provider the person allowed to receive meetings. A model named is that model or an error."""
        states = self.store.runtime_states()
        chat_models = [m for m, r in self.catalog.runtimes.items() if self.catalog.plugin(m).chats]
        providers = getattr(self.chat, "providers", None)
        wanted = request.get("model") or "auto"
        if ":" in wanted:
            return self._hosted(providers, wanted)
        if wanted != "auto":
            if wanted not in chat_models:
                return {"error": f"There is no text model {wanted!r}."}
            return self._local(owner, job_id, wanted, request.get("gpu"))
        running = [m for m in chat_models if (states.get(m) or {}).get("state") == "ready"]
        if running:
            return self._local(owner, job_id, running[0], request.get("gpu"))
        order = [getattr(owner, "default_text_model", None), *(getattr(owner, "text_model_fallbacks", None) or [])]
        order = [m for m in dict.fromkeys(order) if m in chat_models] or chat_models[:1]
        refusals = []
        for model_id in order:
            result = self._local(owner, job_id, model_id, request.get("gpu"))
            if "error" not in result:
                return result
            name = self.catalog.runtimes[model_id].name
            refusals.append(f"{name}: {result['error'].removeprefix(name + ' ')}")
            self.log(f"[text models] job {job_id[:8]}: {refusals[-1]}")
        offered = providers.meeting_ids() if providers else []
        if offered:
            result = self._hosted(providers, offered[0])
            if "error" not in result:
                return result
            refusals.append(f"{offered[0]}: {result['error']}")
        elif providers and providers.hosted_ids():
            refusals.append("No hosted provider is allowed to receive meetings (allow one under Hosted chat models in Host settings).")
        return {"error": "No text model could be started for the notes. " + " ".join(refusals)}

    def _hosted(self, providers, key):
        """A hosted model as the worker takes it, if its provider is allowed to receive meeting content."""
        target = providers.target(key) if providers else None
        if target is None:
            return {"error": f"The hosted model {key!r} is not offered (is its provider set up, answering and ticked?)."}
        if not providers.meetings_allowed(key):
            return {"error": f"{target.provider_name} is not allowed to receive meetings. Allow it under Hosted chat models in Host settings."}
        try:
            headers = target.headers()
        except RuntimeError as exc:
            return {"error": str(exc)}
        return {"base_url": target.url.removesuffix("/chat/completions").removesuffix("/v1"), "url": target.url, "headers": headers, "hosted": True,
                "model": target.model, "model_id": key, "name": f"{target.model} ({target.provider_name})", "thinking_floor": None,
                "sampling": {}, "can_correct": True}

    def _local(self, owner, job_id, wanted, gpu):
        """A local text model, started if it is not running: its address and sampling, or {"error": why it did not start}."""
        runtime = self.catalog.runtimes[wanted]
        states = self.store.runtime_states()
        if (states.get(wanted) or {}).get("state") != "ready":
            result = self._start(wanted, gpu)
            if (self.store.runtime_states().get(wanted) or {}).get("state") != "ready":
                return {"error": _why(result.get("text") or f"{runtime.name} did not start.")}
            with self.lock:
                self.started.setdefault(wanted, set()).add(job_id)
        elif wanted in self.started:
            with self.lock:
                self.started[wanted].add(job_id)
        launch = (self.store.latest_launches().get(wanted) or {}).get("launch") or {}
        preset = runtime.presets.get(launch.get("preset")) or runtime.presets[runtime.default_preset]
        plugin = self.catalog.plugin(wanted)
        served = self.chat._served_model(runtime) if self.chat is not None else "default"
        chat_thinking = getattr(plugin, "chat_thinking", None)
        thinking = (chat_thinking(preset, launch.get("gpus") or preset.gpus) if chat_thinking else None) or {}
        # A model that always thinks (Inkling) cannot be told "no thinking"; its lowest level keeps the thinking brief.
        lowest = thinking["levels"][0] if thinking.get("levels") and not thinking.get("off") else None
        return {"thinking_floor": lowest, "base_url": f"http://127.0.0.1:{runtime.port}", "model": served, "model_id": wanted, "name": runtime.name,
                "sampling": plugin.chat_sampling(preset, launch.get("gpus") or preset.gpus),
                "can_correct": wanted not in (getattr(owner, "no_correction_models", None) or [])}

    def _start(self, model_id, gpu):
        """Start on the asking job's card when the model can run there alone (the one-card flow), else as usual."""
        if gpu is not None:
            cards = self.host_tools._cards(self.host_tools.snapshot())
            name = short((cards.get(gpu) or {}).get("name") or "")
            if name:
                result = self.host_tools.start({"model_id": model_id, "card": name})
                if not result.get("text", "").startswith("Not started"):
                    return result
                self.log(f"[{self.LABEL}] {result.get('note')}; trying its usual cards")
        return self.host_tools.start({"model_id": model_id})


def _why(text):
    """A start refusal as one plain sentence: without "Not started:" and without the advice meant for the chat model."""
    return text.removeprefix("Not started:").split(" Tell the user")[0].strip()


def _post(port, job_id, value, name="text_model", attempts=3):
    from .plugins.worker import _request
    for attempt in range(attempts):
        status, body = _request("POST", f"http://127.0.0.1:{port}/jobs/{job_id}/provide",
                                {"name": name, "value": value}, timeout=10)
        if status is not None:
            return status, body
        time.sleep(2)
    return None, None
