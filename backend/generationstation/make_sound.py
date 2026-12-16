"""One `make_sound` chat tool for every running sound model (sound effects and ambience).

The model gives a description and, if it wants them, a length, a seamless loop, sounds to leave out, steps, how strictly to follow the description, a seed
and which model. This module picks the running model and fills its own fields through the model's `sound` capability
(`plugins/sound.py`), so the chat needs no tool per model. What a model cannot take is left out and said in the result.
"""

WORDS = {"length": "the length", "loop": "the loop", "negative": "the sounds to leave out", "steps": "the steps", "guidance": "how strictly to follow the description", "seed": "the seed"}


class SoundTool:
    def __init__(self, fields_of=None):
        # fields_of(plugin, runtime, mode) -> {field key: InputSpec}; the chat gives the runtime's own (narrowed) form.
        self.fields_of = fields_of or (lambda plugin, runtime, mode: plugin.mode_inputs(mode or None, runtime) or {})

    def _spec(self, item, role):
        _, runtime, plugin = item
        mode = plugin.sound.create
        key = plugin.sound.roles.get(mode, {}).get(role)
        return key, (self.fields_of(plugin, runtime, mode).get(key) if key else None)

    def schema(self, running):
        """The tool for the sound models running now (a list of (model_id, runtime, plugin)), or None."""
        if not running:
            return None
        lines = [("Make a sound effect or ambience (waves, birdsong, rain, a street, footsteps) with a sound model running now. Describe "
                  "what can be heard in `prompt`; everything else is optional.")]
        for item in running:
            model_id, runtime, plugin = item
            parts = []
            _, length = self._spec(item, "length")
            parts.append(f"length {length.minimum} to {length.maximum} seconds" if length is not None and length.maximum else "no length setting")
            parts += [text for role, text in (("loop", "a seamless loop"), ("negative", "sounds to leave out"), ("steps", "steps"), ("guidance", "guidance")) if self._spec(item, role)[1] is not None]
            lines.append(f"- {runtime.name} (id {model_id}): {plugin.sound.guidance} Takes: " + "; ".join(parts) + ".")
        properties = {
            "prompt": {"type": "string", "maxLength": 1000, "description": "What can be heard, near and far, in a sentence or two."},
            "length": {"type": "integer", "description": "Seconds of sound; clamped to what the model allows."},
            "loop": {"type": "boolean", "description": "Make the end flow back into the start, for ambience played on repeat."},
            "negative": {"type": "string", "maxLength": 300, "description": "Sounds to steer away from, such as \"music, speech\", for models that take it."},
            "steps": {"type": "integer", "description": "Refinement steps, for models that take them; leave out for the model's own."},
            "guidance": {"type": "number", "description": "How strictly to follow the description (1.0 to 10.0); leave out for the model's own."},
            "seed": {"type": "integer", "description": "A seed, to repeat a sound."},
        }
        if len(running) > 1:
            properties["model"] = {"type": "string", "enum": [model_id for model_id, _, _ in running],
                                   "description": "Which model. Leave out to let the tool choose."}
        return {"type": "function", "function": {"name": "make_sound", "description": "\n".join(lines)[:4000],
                                                 "parameters": {"type": "object", "properties": properties, "required": ["prompt"]}}}

    def plan(self, arguments, running):
        """(model_id, runtime, plugin, mode, inputs, references, notes) for a call, or ValueError saying what is wrong."""
        prompt = arguments.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Describe the sound in `prompt`.")
        by_id = {item[0]: item for item in running}
        asked = arguments.get("model")
        if asked is not None and asked not in by_id:
            raise ValueError(f"{asked} is not running. Running: {', '.join(by_id)}.")
        chosen = by_id[asked] if asked else running[0]
        model_id, runtime, plugin = chosen
        mode = plugin.sound.create
        roles = plugin.sound.roles[mode]
        form = self.fields_of(plugin, runtime, mode)
        loop = arguments.get("loop")
        values = {"prompt": prompt.strip(), "length": arguments.get("length"), "loop": None if loop is None else ("yes" if loop else "no"),
                  "negative": arguments.get("negative"),
                  "steps": arguments.get("steps"), "guidance": arguments.get("guidance"), "seed": arguments.get("seed")}
        inputs = {"mode": mode} if plugin.modes else {}
        notes = []
        for role, value in values.items():
            if value in (None, ""):
                continue
            field = roles.get(role)
            if field is None or field not in form:
                notes.append(f"{WORDS.get(role, role)} (this model has no place for it)")
                continue
            spec = form[field]
            if spec.kind == "int":
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    notes.append(f"{WORDS.get(role, role)} (it was not a number)")
                    continue
                number = number * (spec.scale or 1)  # a guidance of 4.0 is kept as 40
                value = int(round(number))
                if spec.minimum is not None:
                    value = max(spec.minimum, value)
                if spec.maximum is not None:
                    value = min(spec.maximum, value)
            inputs[field] = value
        return model_id, runtime, plugin, mode, inputs, {}, notes
