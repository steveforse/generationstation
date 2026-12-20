import sys

import pytest

from generationstation.plugins.worker import WORKERS_DIR

sys.path.insert(0, str(WORKERS_DIR))
import linux_step  # noqa: E402


def test_on_windows_a_step_runs_inside_wsl(monkeypatch):
    monkeypatch.setattr(linux_step, "ON_WINDOWS", True)
    assert linux_step.step_argv("Ubuntu", "bash", "-lc", "echo hi") == ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-lc", "echo hi"]
    assert linux_step.step_env() is None  # WSL starts with its own environment


def test_on_linux_a_step_runs_directly_and_sees_every_card(monkeypatch):
    monkeypatch.setattr(linux_step, "ON_WINDOWS", False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "FASTEST_FIRST")
    assert linux_step.step_argv("Ubuntu", "bash", "-lc", "echo hi") == ["bash", "-lc", "echo hi"]
    env = linux_step.step_env()
    # the step picks its card by nvidia-smi index itself, as it does inside WSL
    assert "CUDA_VISIBLE_DEVICES" not in env and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


@pytest.mark.parametrize("module", ["breeze_tts_linux_worker", "h2o_linux", "transcribe_linux_worker", "unlimited_svg_linux_worker",
                                    "fish_drama3_worker", "meeting_notes_worker"])
def test_no_worker_calls_wsl_directly(module):
    source = (WORKERS_DIR / f"{module}.py").read_text(encoding="utf-8")
    assert '["wsl.exe"' not in source
