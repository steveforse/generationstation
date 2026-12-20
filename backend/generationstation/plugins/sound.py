"""What a sound model can do, in one shape, so one page can serve every sound model.

A sound plugin (sound effects and ambience: waves, birdsong, a waterfall, footsteps) declares a `sound` capability next to its fields.
The Sounds page reads it to give that model's guidance for describing a sound, and to carry what the person typed from one model to
another by *role* instead of by each model's own field names. The chat's one `make_sound` tool fills a model's fields through it.
"""
from pydantic import BaseModel, ConfigDict

ROLES = ("prompt", "length", "loop", "negative", "steps", "guidance", "seed")


class SoundInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # How to describe a sound to this model, in a sentence or two.
    guidance: str
    # The tab that makes a sound from a description ("" is a plugin with no tabs).
    create: str = ""
    # tab -> role -> the field that holds it there.
    roles: dict[str, dict[str, str]]

    def check(self, plugin) -> list[str]:
        """Problems with this declaration against the plugin's own tabs and fields (a test runs it for each sound plugin)."""
        problems = []
        for mode, roles in self.roles.items():
            if plugin.modes and mode not in plugin.modes:
                problems.append(f"roles for the missing mode {mode!r}")
                continue
            fields = plugin.modes[mode].inputs if plugin.modes else plugin.inputs
            if "prompt" not in roles:
                problems.append(f"{mode!r} has no prompt role")
            for role, key in roles.items():
                if role not in ROLES:
                    problems.append(f"{mode!r}: unknown role {role!r}")
                if key not in fields:
                    problems.append(f"{mode!r}: role {role} names the missing field {key!r}")
        if self.create not in self.roles:
            problems.append(f"create names the tab {self.create!r}, which has no roles")
        return problems

    def for_runtime(self, fields_of) -> "SoundInfo":
        """The same capability with the roles whose field this model's form does not have taken out."""
        roles = {mode: {role: key for role, key in mapping.items() if key in (fields_of(mode) or {})} for mode, mapping in self.roles.items()}
        return self.model_copy(update={"roles": roles})
