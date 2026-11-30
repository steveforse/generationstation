"""The OpenCode compat shim (tools/opencode-compat-shim): an OpenAI-shaped proxy that tunnels OpenCode's free-tier models through the OpenCode CLI.

The shim is a separate long-running process on this computer. A hosted provider with a "launcher" of kind opencode-shim (see providers.py)
can start it, stop it and check it. Only a shim this app started is stopped: its PID is in tools/opencode-compat-shim/.run/shim-<port>.pid.
The address is always a loopback one (the launcher checks that).
"""
import os
import signal
import subprocess
import time
import urllib.request

from .config import ROOT

SHIM_DIR = ROOT / "tools" / "opencode-compat-shim"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18788


def pid_file(port):
    return SHIM_DIR / ".run" / f"shim-{port}.pid"


def healthy(host=DEFAULT_HOST, port=DEFAULT_PORT):
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=3) as response:
            return response.status == 200
    except (OSError, ValueError):
        return False


def status(host=DEFAULT_HOST, port=DEFAULT_PORT):
    """(running, message) in plain words."""
    if healthy(host, port):
        return True, f"Running on {host}:{port}."
    return False, f"Not running on {host}:{port}."


def ensure_running(host=DEFAULT_HOST, port=DEFAULT_PORT, timeout=30):
    """Start the shim if it is not answering; (ok, message) in plain words. Idempotent."""
    if healthy(host, port):
        return True, f"The OpenCode shim is already running on {host}:{port}."
    if not SHIM_DIR.is_dir():
        return False, "The OpenCode shim is not found at tools/opencode-compat-shim."
    if os.name == "nt":
        cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SHIM_DIR / "start_proxy.ps1"),
               "-Port", str(port), "-BindHost", host]
    else:
        cmd = ["bash", str(SHIM_DIR / "start.sh"), str(port), host]
    try:
        completed = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=timeout + 15)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"The OpenCode shim could not be started: {exc}"
    if healthy(host, port):
        return True, f"The OpenCode shim is up on {host}:{port}."
    detail = (completed.stdout or "").strip() or (completed.stderr or "").strip()
    return False, "The OpenCode shim did not come up. " + detail if detail else "The OpenCode shim did not come up."


def stop(host=DEFAULT_HOST, port=DEFAULT_PORT):
    """Stop the shim this app started (the PID in its pid file); (ok, message). A shim it did not start is left running."""
    if not healthy(host, port):
        pid_file(port).unlink(missing_ok=True)
        return True, f"The OpenCode shim is not running on {host}:{port}."
    path = pid_file(port)
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False, f"The shim on {host}:{port} was not started by Generation Station, so it is left running. Stop it where it was started."
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, text=True, timeout=15, check=False)
        else:
            os.kill(pid, signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        pass
    for _ in range(20):
        if not healthy(host, port):
            break
        time.sleep(0.25)
    path.unlink(missing_ok=True)
    if healthy(host, port):
        return False, f"The OpenCode shim on {host}:{port} did not stop."
    return True, f"The OpenCode shim on {host}:{port} is stopped."
