"""The OpenCode compat shim's starter and stopper: a healthy shim is left alone, the start script gets the address,
and only a shim this app started (its PID in the pid file) is stopped."""
import subprocess

import generationstation.opencode_shim as shim


def test_a_healthy_shim_is_left_alone(monkeypatch):
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: True)
    ok, message = shim.ensure_running()
    assert ok and "already running" in message


def test_a_missing_shim_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: False)
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path / "no-such-shim")
    ok, message = shim.ensure_running()
    assert not ok and "not found" in message


def test_the_start_script_gets_the_address_and_the_shim_is_waited_for(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path)
    (tmp_path / "start.sh").write_text("#!/bin/sh\n")
    (tmp_path / "start_proxy.ps1").write_text("")
    calls, state = [], {"up": False}

    def fake_run(cmd, capture_output=None, text=None, timeout=None, check=None):
        calls.append(cmd)
        state["up"] = True
        return subprocess.CompletedProcess(cmd, 0, "up after 1s", "")

    monkeypatch.setattr(shim.subprocess, "run", fake_run)
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: state["up"])
    ok, message = shim.ensure_running(host="127.0.0.1", port=18790)
    assert ok and "18790" in message
    assert len(calls) == 1 and calls[0][0] in ("bash", "powershell")
    assert "18790" in calls[0] and "127.0.0.1" in calls[0]


def test_a_shim_that_does_not_come_up_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path)
    (tmp_path / "start.sh").write_text("#!/bin/sh\n")
    monkeypatch.setattr(shim.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 1, "FAILED to start", ""))
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: False)
    ok, message = shim.ensure_running()
    assert not ok and "did not come up" in message and "FAILED to start" in message


def test_a_shim_not_started_here_is_left_running(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path)
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: True)
    killed = []
    monkeypatch.setattr(shim.os, "kill", lambda pid, sig: killed.append(pid))
    ok, message = shim.stop(port=18788)
    assert not ok and "not started by Generation Station" in message and not killed


def test_stop_ends_only_the_process_whose_pid_was_recorded(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path)
    (tmp_path / ".run").mkdir()
    (tmp_path / ".run" / "shim-18788.pid").write_text("4242\n")
    state = {"up": True}
    killed = []

    def fake_kill(pid, sig):
        killed.append((pid, sig))
        state["up"] = False

    monkeypatch.setattr(shim.os, "kill", fake_kill)
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: state["up"])
    ok, message = shim.stop(port=18788)
    assert ok and "stopped" in message
    assert killed and killed[0][0] == 4242
    assert not (tmp_path / ".run" / "shim-18788.pid").exists()


def test_stop_of_a_shim_that_is_not_running_is_a_no_op(monkeypatch, tmp_path):
    monkeypatch.setattr(shim, "SHIM_DIR", tmp_path)
    monkeypatch.setattr(shim, "healthy", lambda host=None, port=None: False)
    ok, message = shim.stop(port=18788)
    assert ok and "not running" in message
