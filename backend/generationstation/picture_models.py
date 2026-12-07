"""Picture models for worker jobs that ask for one (plugins with `picture_model_jobs`, such as the sprite sheet workflow).

A worker job calls job.need("picture_model", {"model": "auto" | <model id>, "needs": ["pixel_art"]}) and waits. As with text
models (text_models.py, whose polling, answering and clean-up this reuses), the broker picks a picture model, starts it through
the host's own start path unless it is already running, and answers with where it listens and where it writes its files. A
model the broker started is stopped again when no job that asked for it is still running.

"pixel_art" in `needs` limits the choice to a model with the pixel-art LoRAs (a preset with `pixel_loras`, Krea 2).
"""
from .text_models import TextModelBroker, _why


class PictureModelBroker(TextModelBroker):
    NEED = "picture_model"
    FLAG = "picture_model_jobs"
    LABEL = "picture models"

    def _able(self, needs):
        """Picture models that can do what the job needs, in catalog order."""
        able = []
        for model_id, runtime in self.catalog.runtimes.items():
            plugin = self.catalog.plugin(model_id)
            if plugin.image is None or plugin.image.traces:
                continue
            if "pixel_art" in needs and not any(preset.options.get("pixel_loras") for preset in runtime.presets.values()):
                continue
            able.append(model_id)
        return able

    def _provide(self, owner, job_id, request):
        needs = request.get("needs") or []
        able = self._able(needs)
        wanted = request.get("model") or "auto"
        if wanted != "auto":
            if wanted not in able:
                return {"error": f"There is no picture model {wanted!r} that can do this."}
            order = [wanted]
        else:
            states = self.store.runtime_states()
            order = sorted(able, key=lambda m: (states.get(m) or {}).get("state") != "ready")  # a running one first
        if not order:
            what = "draws pixel art (Krea 2 with the pixel-art LoRAs)" if "pixel_art" in needs else "makes pictures"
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
