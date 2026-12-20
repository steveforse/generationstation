"""Picture models for worker jobs that ask for one (plugins with `picture_model_jobs`, such as the sprite sheet workflow).

A worker job calls job.need("picture_model", {"model": "auto" | <model id>, "needs": ["pixel_art"]}) and waits. As with text
models (text_models.py, whose polling, answering and clean-up this reuses), the broker picks a picture model, starts it through
the host's own start path unless it is already running, and answers with where it listens and where it writes its files. A
model the broker started is stopped again when no job that asked for it is still running.

"pixel_art" in `needs` limits the choice to a model with the pixel-art LoRAs (a preset with `pixel_loras`, Krea 2);
"video_loop" to a video model that takes a first and a last frame (so a clip can start and end on the same picture).
`prefer` lists models to try first. `release` lists models this job asked for before and is done with: the broker stops
each one it started that no other running job still uses, so the next model has the card (a job that drew with Krea 2 and
films with H3 next). Before starting a model, the broker also stops each model it started whose jobs have all ended, so a
job queued right behind one that filmed with H3 can have Krea 2 without waiting for the next pass.
"""
from .text_models import TERMINAL, TextModelBroker, _why


class PictureModelBroker(TextModelBroker):
    NEED = "picture_model"
    FLAG = "picture_model_jobs"
    LABEL = "picture models"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.owners = {}  # job id -> (its runtime, its plugin), to ask whether it is still running

    def _answer(self, owner_id, owner, plugin, job_id, request):
        with self.lock:
            self.owners[job_id] = (owner, plugin)
        super()._answer(owner_id, owner, plugin, job_id, request)

    def _running(self, job_id):
        """Whether a job that asked for a model is still running (True when the broker cannot tell)."""
        owner, plugin = self.owners.get(job_id, (None, None))
        if plugin is None:
            return True
        try:
            record = plugin.job_status(owner, job_id) or {}
        except Exception:  # noqa: BLE001 - unknown counts as running, so nothing is stopped under it
            return True
        return record.get("status") not in TERMINAL

    def _free_ended(self, job_id):
        """Stop each model the broker started whose jobs (other than this one) have all ended."""
        with self.lock:
            candidates = [(m, set(holders)) for m, holders in self.started.items() if job_id not in holders]
        for model_id, holders in candidates:
            if any(self._running(j) for j in holders) or self._chatting(model_id):
                continue
            with self.lock:
                if self.started.get(model_id) != holders:
                    continue  # someone else took it meanwhile
                self.started.pop(model_id, None)
                for j in holders:
                    self.owners.pop(j, None)
            result = self.host_tools.stop({"model_id": model_id})
            self.log(f"[{self.LABEL}] stopped {model_id} before starting another: {result.get('note')}")

    def _able(self, needs):
        """Picture models that can do what the job needs, in catalog order."""
        able = []
        for model_id, runtime in self.catalog.runtimes.items():
            plugin = self.catalog.plugin(model_id)
            if "video_loop" not in needs and (plugin.image is None or plugin.image.traces):
                continue
            if "pixel_art" in needs and not any(preset.options.get("pixel_loras") for preset in runtime.presets.values()):
                continue
            video = getattr(plugin, "video", None)
            if "video_loop" in needs and not (video and any("last" in roles for roles in video.roles.values())):
                continue
            able.append(model_id)
        return able

    def _provide(self, owner, job_id, request):
        self._let_go(job_id, request.get("release") or [])
        needs = request.get("needs") or []
        able = self._able(needs)
        wanted = request.get("model") or "auto"
        if wanted != "auto":
            if wanted not in able:
                return {"error": f"There is no picture model {wanted!r} that can do this."}
            order = [wanted]
        else:
            states = self.store.runtime_states()
            prefer = [m for m in request.get("prefer") or [] if m in able]
            # The preferred ones in their order, then a running one, then the rest in catalog order.
            order = prefer + sorted((m for m in able if m not in prefer),
                                    key=lambda m: (states.get(m) or {}).get("state") != "ready")
        if not order:
            what = ("draws pixel art (Krea 2 with the pixel-art LoRAs)" if "pixel_art" in needs else
                    "films a clip between a first and a last frame" if "video_loop" in needs else "makes pictures")
            return {"error": f"No picture model in this host's catalog {what}."}
        refusals = []
        for model_id in order:
            result = self._picture(job_id, model_id)
            if "error" not in result:
                return result
            refusals.append(result["error"])
            self.log(f"[{self.LABEL}] job {job_id[:8]}: {result['error']}")
        return {"error": " ".join(refusals)}

    def _picture(self, job_id, model_id):
        runtime = self.catalog.runtimes[model_id]
        if (self.store.runtime_states().get(model_id) or {}).get("state") != "ready":
            self._free_ended(job_id)
            result = self._start(model_id, None)
            if (self.store.runtime_states().get(model_id) or {}).get("state") != "ready":
                return {"error": _why(result.get("text") or f"{runtime.name} did not start.")}
            with self.lock:
                self.started.setdefault(model_id, set()).add(job_id)
        elif model_id in self.started:
            with self.lock:
                self.started[model_id].add(job_id)
        plugin = self.catalog.plugin(model_id)
        return {"model_id": model_id, "name": runtime.name, "port": runtime.port, "output_dir": str(plugin.output_dir(runtime))}


    def _let_go(self, job_id, models):
        """Stop each model in `models` the broker started that no job but this one still holds."""
        for model_id in models:
            with self.lock:
                holders = self.started.get(model_id)
                if holders is None or job_id not in holders:
                    continue
                holders.discard(job_id)
                if holders:
                    continue
                self.started.pop(model_id, None)
            result = self.host_tools.stop({"model_id": model_id})
            self.log(f"[{self.LABEL}] job {job_id[:8]} is done with {model_id}: {result.get('note')}")
