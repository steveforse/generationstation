"""Run a worker's Linux step: inside WSL on Windows, or directly on a Linux host (which has no WSL).

The step's own command line (the heartbeat watchdog, then bash) is the same either way. Inside WSL a step sees every card
in nvidia-smi order, because the worker's CUDA_VISIBLE_DEVICES does not reach it, and the steps choose their own card
with an explicit CUDA_VISIBLE_DEVICES. `step_env` gives a step on Linux the same view.
"""
from __future__ import annotations

import os

ON_WINDOWS = os.name == "nt"
WHERE = " in WSL" if ON_WINDOWS else ""  # for log lines: where the step runs


def step_argv(distro, *argv):
    """The command line that runs `argv` in WSL distribution `distro` on Windows, or `argv` itself elsewhere."""
    return ["wsl.exe", "-d", str(distro), "--", *argv] if ON_WINDOWS else list(argv)


def step_env():
    """The environment for a step: None on Windows (WSL starts its own), else this process's environment with every card
    visible, numbered in nvidia-smi order."""
    if ON_WINDOWS:
        return None
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return env
