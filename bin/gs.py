#!/usr/bin/env python3
"""Start, stop and restart the Generation Station API and frontend.

Run with the host's Python (on Windows, backend/.venv/Scripts/python.exe):

    python bin/gs.py            # dev: API + Vite with hot reload (default)
    python bin/gs.py serve      # build frontend/dist, then serve it from the API
    python bin/gs.py status     # what is running, with the models under the API
    python bin/gs.py stop       # stop the app and the models it started
    python bin/gs.py restart    # stop, then start again in the same mode
    python bin/gs.py --help

Bind addresses and ports come from .env (GS_API_HOST, GS_API_PORT,
GS_FRONTEND_HOST, GS_FRONTEND_PORT); the flags override them.

A running app records its processes in runtime/gs-run.json, so stop finds it
from any terminal, also after the launcher itself was killed. Without that file
it looks for our API and Vite on their ports. --keep-models leaves the model
servers running when the app stops; the next start re-adopts the ready ones.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
RUN_FILE = ROOT / "runtime" / "gs-run.json"
IS_WINDOWS = os.name == "nt"
PARTS = ("launcher", "api", "vite")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start, stop and restart the Generation Station API and frontend.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("dev", "serve", "status", "stop", "restart"),
        default="dev",
        help="dev (API + Vite, the default), serve (built dist + API), status, stop, "
        "or restart (in the mode it was running in)",
    )
    parser.add_argument("--api-host", help="API bind address (default GS_API_HOST or 127.0.0.1)")
    parser.add_argument("--api-port", type=int, help="API port (default GS_API_PORT or 8000)")
    parser.add_argument("--frontend-host", help="Vite bind address (default GS_FRONTEND_HOST or localhost)")
    parser.add_argument("--frontend-port", type=int, help="Vite port (default GS_FRONTEND_PORT or 5173)")
    parser.add_argument("--reload", action="store_true", help="reload the API when Python files change")
    parser.add_argument("--db", action="store_true", help="start PostgreSQL and apply migrations first")
    parser.add_argument(
        "--keep-models",
        action="store_true",
        help="stop and restart: leave running model servers up for the next start to re-adopt",
    )
    parser.add_argument("--dry-run", action="store_true", help="print what would run or stop, and do nothing")
    return parser.parse_args()


def load_settings(args: argparse.Namespace):
    sys.path.insert(0, str(ROOT / "backend"))
    from generationstation.config import Settings

    overrides = {}
    if args.api_host:
        overrides["api_host"] = args.api_host
    if args.api_port:
        overrides["api_port"] = args.api_port
    if args.frontend_host:
        overrides["frontend_host"] = args.frontend_host
    if args.frontend_port:
        overrides["frontend_port"] = args.frontend_port
    return Settings(**overrides)


def display_host(host: str) -> str:
    return "localhost" if host in ("0.0.0.0", "::") else host


def npm_path() -> str:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if not npm:
        raise SystemExit("npm was not found on PATH; install Node.js 24 or newer.")
    return npm


def run_npm(arguments: list[str], *, dry_run: bool) -> None:
    command = [npm_path(), *arguments]
    print("$", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=FRONTEND, check=True)


def ensure_node_modules(*, dry_run: bool) -> None:
    if (FRONTEND / "node_modules").is_dir():
        return
    run_npm(["ci"] if (FRONTEND / "package-lock.json").is_file() else ["install"], dry_run=dry_run)


def start_db() -> None:
    docker = shutil.which("docker")
    if not docker:
        raise SystemExit("docker was not found on PATH; start PostgreSQL yourself or install Docker.")
    print("$ docker compose up -d db", flush=True)
    subprocess.run([docker, "compose", "up", "-d", "db"], cwd=ROOT, check=True)
    print("$ alembic upgrade head", flush=True)
    subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "backend/alembic.ini", "upgrade", "head"],
        cwd=ROOT,
        check=True,
    )


def api_command(settings, reload: bool) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "generationstation.app:create_app",
        "--factory",
        "--host",
        settings.api_host,
        "--port",
        str(settings.api_port),
    ]
    if reload:
        command.append("--reload")
    return command


def allowed_origins(raw: str | None, host: str, port: int) -> list[str]:
    try:
        origins = json.loads(raw) if raw else []
    except json.JSONDecodeError:
        origins = []
    if not isinstance(origins, list):
        origins = []
    hosts = ["localhost", "127.0.0.1"] if host in ("localhost", "127.0.0.1") else [host]
    for item in hosts:
        origin = f"http://{item}:{port}"
        if origin not in origins:
            origins.append(origin)
    return origins


def child_env(settings, *, dev: bool) -> dict[str, str]:
    env = os.environ.copy()
    env["GS_API_HOST"] = settings.api_host
    env["GS_API_PORT"] = str(settings.api_port)
    env["GS_FRONTEND_HOST"] = settings.frontend_host
    env["GS_FRONTEND_PORT"] = str(settings.frontend_port)
    if dev:
        env["GS_ALLOWED_ORIGINS"] = json.dumps(
            allowed_origins(env.get("GS_ALLOWED_ORIGINS"), settings.frontend_host, settings.frontend_port)
        )
    return env


# ---- processes -------------------------------------------------------------


def _psutil():
    try:
        import psutil
    except ImportError:
        raise SystemExit("psutil is missing; run bin/gs with the backend's Python (backend/.venv).") from None
    return psutil


def _cmdline(proc) -> str:
    psutil = _psutil()
    try:
        return " ".join(proc.cmdline())
    except psutil.Error:
        return ""


def is_api(proc) -> bool:
    cmd = _cmdline(proc)
    return "uvicorn" in cmd and "generationstation.app" in cmd


def is_vite(proc) -> bool:
    cmd = _cmdline(proc)
    return "vite" in cmd or ("npm" in cmd and "run dev" in cmd)


def is_reload_worker(proc) -> bool:
    # uvicorn --reload runs the app in a multiprocessing child of the API process.
    return "multiprocessing" in _cmdline(proc)


def record(proc) -> dict:
    return {"pid": proc.pid, "created": proc.create_time()}


def live(entry):
    """The process an entry of the run file names, if it is still that same process."""
    psutil = _psutil()
    if not isinstance(entry, dict):
        return None
    try:
        proc = psutil.Process(int(entry["pid"]))
        if abs(proc.create_time() - float(entry["created"])) > 0.01:
            return None  # the PID was reused by an unrelated process
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return None
    except (psutil.Error, KeyError, TypeError, ValueError):
        return None
    return proc


def children(proc, *, recursive: bool = False) -> list:
    psutil = _psutil()
    try:
        return proc.children(recursive=recursive)
    except psutil.Error:
        return []


def tree(proc) -> list:
    return [proc, *children(proc, recursive=True)]


def api_processes(root) -> list:
    """The API itself (the venv launcher, uvicorn, its reload worker), not the model servers under it."""
    procs, stack = [root], [root]
    while stack:
        for child in children(stack.pop()):
            if is_api(child) or is_reload_worker(child):
                procs.append(child)
                stack.append(child)
    return procs


def model_processes(api_root) -> list:
    """Top-level model servers started by the API (each may run an engine under it)."""
    own = {p.pid for p in api_processes(api_root)}
    return [c for p in api_processes(api_root) for c in children(p) if c.pid not in own]


def listening_on(port: int, matches):
    """Our own API or Vite process listening on `port` (found by its command line, so no root is needed)."""
    psutil = _psutil()
    for proc in psutil.process_iter():
        if not matches(proc):
            continue
        try:
            conns = proc.net_connections(kind="tcp")
        except psutil.Error:
            continue
        if any(c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port for c in conns):
            top = proc
            while True:  # climb to the process that started it (the venv launcher, `cmd /c vite`)
                try:
                    parent = top.parent()
                except psutil.Error:
                    parent = None
                if parent is None or not matches(parent):
                    return top
                top = parent
    return None


def read_run_file() -> dict:
    try:
        data = json.loads(RUN_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_run_file(data: dict) -> None:
    RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RUN_FILE.with_name(RUN_FILE.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, RUN_FILE)


def remove_run_file(launcher: dict | None = None) -> None:
    """Remove the run file; with `launcher`, only if it is still that launcher's."""
    if launcher is not None and read_run_file().get("launcher") != launcher:
        return
    try:
        RUN_FILE.unlink()
    except OSError:
        pass


def find_running(settings) -> tuple[dict, dict]:
    data = read_run_file()
    found = {part: live(data.get(part)) for part in PARTS}
    for part, matches, ports in (
        ("api", is_api, {data.get("api_port"), settings.api_port}),
        ("vite", is_vite, {data.get("frontend_port"), settings.frontend_port}),
    ):
        for port in ports:
            if found[part] is None and isinstance(port, int):
                found[part] = listening_on(port, matches)
    return found, data


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def terminate(procs: list, timeout: float = 5.0) -> None:
    psutil = _psutil()
    for proc in procs:
        try:
            proc.terminate()
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    for proc in alive:
        try:
            proc.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=timeout)


def api_request(settings, port: int, method: str, path: str, *, key: str | None = None, timeout: float = 5.0):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    request.add_header("Authorization", f"Bearer {settings.api_token.get_secret_value()}")
    if key:
        request.add_header("Idempotency-Key", key)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read()
    return json.loads(body) if body else None


def model_states(settings, port: int) -> dict[str, str] | None:
    """Each local model's state from the API, or None when the API does not answer."""
    try:
        models = api_request(settings, port, "GET", "/api/models")
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if isinstance(models, dict):
        models = models.get("models", [])
    return {m["id"]: m.get("state", "") for m in models if isinstance(m, dict) and "id" in m}


def unload_models(settings, port: int, timeout: float = 120.0) -> None:
    """Ask the API to stop its ready models (adopted ones too) and wait, so their state is recorded."""
    states = model_states(settings, port)
    ready = [m for m, state in (states or {}).items() if state == "ready"]
    if not ready:
        return
    print(f"Stopping {', '.join(ready)} through the API...", flush=True)
    stamp = int(time.time() * 1000)
    for model in ready:
        try:
            api_request(settings, port, "POST", f"/api/models/{model}/unload", key=f"gs-stop-{model}-{stamp}")
        except (urllib.error.URLError, OSError, ValueError) as error:
            print(f"  {model}: the API refused the stop ({error}); it is stopped with the API instead.", flush=True)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = model_states(settings, port)
        if states is None or not any(states.get(m) in ("ready", "unloading") for m in ready):
            return
        time.sleep(1)
    print(f"Models still stopping after {timeout:g}s; stopping them with the API.", flush=True)


def describe(found: dict, data: dict, models: dict[str, str] | None = None) -> list[str]:
    lines = []
    if found["launcher"]:
        lines.append(f"launcher  PID {found['launcher'].pid} ({data.get('command', 'dev')})")
    if found["api"]:
        lines.append(f"API       PID {found['api'].pid}, port {data.get('api_port', '?')}")
    if found["vite"]:
        lines.append(f"Vite      PID {found['vite'].pid}, port {data.get('frontend_port', '?')}")
    for model, state in (models or {}).items():
        if state not in ("unloaded", ""):
            lines.append(f"model     {model} ({state})")
    return lines


# ---- commands --------------------------------------------------------------


def status(settings) -> int:
    found, data = find_running(settings)
    data = {"api_port": settings.api_port, "frontend_port": settings.frontend_port, **data}
    if not any(found.values()):
        print("Generation Station is not running.")
        return 1
    if not found["launcher"]:
        print("The launcher is gone; its API or Vite is still running (bin/gs stop cleans up).")
    models = model_states(settings, data["api_port"]) if found["api"] else None
    print("\n".join(describe(found, data, models)))
    return 0


def stop_app(settings, *, keep_models: bool, dry_run: bool) -> int:
    found, data = find_running(settings)
    data = {"api_port": settings.api_port, "frontend_port": settings.frontend_port, **data}
    if not any(found.values()):
        print("Generation Station is not running.")
        remove_run_file()
        return 0

    # Never stop this process or the ones that started it (bin/gs runs as a child of a venv launcher).
    mine = {os.getpid(), os.getppid()}
    targets, models = {}, []
    if found["launcher"] and not keep_models:
        targets.update((p.pid, p) for p in tree(found["launcher"]))
    if found["vite"]:
        targets.update((p.pid, p) for p in tree(found["vite"]))
    if found["api"]:
        models = model_processes(found["api"])
        group = api_processes(found["api"]) if keep_models else tree(found["api"])
        targets.update((p.pid, p) for p in group)
    if keep_models:
        for model in models:
            for proc in tree(model):
                targets.pop(proc.pid, None)
    procs = [p for pid, p in targets.items() if pid not in mine]

    states = model_states(settings, data["api_port"]) if found["api"] else None
    print("Stopping:")
    print("  " + "\n  ".join(describe(found, data, states)))
    if keep_models:
        print("Leaving the models running; the next start re-adopts the ready ones.")
    elif any(s not in ("unloaded", "") for s in (states or {}).values()) or models:
        print("The models stop too (--keep-models leaves them running).")
    if dry_run:
        return 0

    if found["api"] and not keep_models:
        unload_models(settings, data["api_port"])
    if keep_models and found["api"]:
        # The API first, and gone before anything else: a launcher that sees Vite exit while its API still runs stops
        # the API's whole tree, the models included. Once the API has exited, its models no longer sit under it.
        first = [p for p in procs if p.pid in {q.pid for q in api_processes(found["api"])}]
        terminate(first)
        procs = [p for p in procs if p not in first]
    terminate(procs)
    if keep_models and found["launcher"] and found["launcher"].pid not in mine:
        # Only now: a launcher that outlived its API has nothing left to clean up, so its own
        # cleanup (which stops the API's whole tree, models included) cannot reach the models.
        terminate([found["launcher"]])
    deadline = time.monotonic() + 10
    ports = [data["api_port"], data["frontend_port"]]
    while time.monotonic() < deadline and any(port_in_use(p) for p in ports):
        time.sleep(0.25)
    busy = [p for p in ports if port_in_use(p)]
    remove_run_file()
    if busy:
        print(f"Stopped, but port(s) {', '.join(map(str, busy))} are still in use by another program.")
        return 1
    print("Stopped.")
    return 0


def refuse_if_running(settings) -> bool:
    found, data = find_running(settings)
    if any(found.values()):
        data = {"api_port": settings.api_port, "frontend_port": settings.frontend_port, **data}
        print("Generation Station is already running:")
        print("  " + "\n  ".join(describe(found, data)))
        print("Use bin/gs stop, or bin/gs restart.")
        return True
    for port in (settings.api_port, settings.frontend_port):
        if port_in_use(port):
            print(f"Port {port} is in use by another program; free it or choose another port.")
            return True
    return False


def install_stop_signals() -> None:
    """Make termination (not just Ctrl+C) run the cleanup that stops the API and Vite."""

    def handler(signum, frame):
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, handler)
        except (OSError, ValueError):
            pass


def spawn(command: list[str], env: dict[str, str], cwd: Path) -> subprocess.Popen:
    kwargs = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, cwd=cwd, env=env, **kwargs)


def stop(process: subprocess.Popen) -> None:
    """Stop a child and everything under it (the API's model servers included, as on Ctrl+C)."""
    if process.poll() is not None:
        return
    psutil = _psutil()
    try:
        procs = tree(psutil.Process(process.pid))
    except psutil.Error:
        return
    terminate(procs)


def wait_for_api(port: int, process: subprocess.Popen, timeout: float = 30.0) -> bool:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=1) as response:
                if response.status == 200:
                    print(f"API ready at {url}", flush=True)
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    print(f"API not ready after {timeout:g}s; continuing.", flush=True)
    return True


class RunRecord:
    """runtime/gs-run.json for this launcher: written as each part starts, removed when it exits."""

    def __init__(self, settings, command: str):
        psutil = _psutil()
        self.launcher = record(psutil.Process(os.getpid()))
        self.data = {
            "command": command,
            "launcher": self.launcher,
            "api_port": settings.api_port,
            "frontend_port": settings.frontend_port,
        }
        write_run_file(self.data)

    def add(self, part: str, process: subprocess.Popen) -> None:
        psutil = _psutil()
        try:
            self.data[part] = record(psutil.Process(process.pid))
        except psutil.Error:
            return
        write_run_file(self.data)

    def close(self) -> None:
        remove_run_file(self.launcher)


def serve(settings, env: dict[str, str], *, reload: bool, dry_run: bool) -> int:
    ensure_node_modules(dry_run=dry_run)
    run_npm(["run", "build"], dry_run=dry_run)
    command = api_command(settings, reload)
    print("$", " ".join(command), flush=True)
    print(f"Dashboard: http://{display_host(settings.api_host)}:{settings.api_port}", flush=True)
    if dry_run:
        return 0

    run = RunRecord(settings, "serve")
    api_process = None
    try:
        api_process = spawn(command, env, ROOT)
        run.add("api", api_process)
        while True:
            code = api_process.poll()
            if code is not None:
                print(f"API exited with {code}.", flush=True)
                return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        if api_process is not None and api_process.poll() is None:
            unload_models(settings, settings.api_port)
        return 0
    finally:
        if api_process is not None:
            stop(api_process)
        run.close()


def dev(settings, env: dict[str, str], *, reload: bool, dry_run: bool) -> int:
    ensure_node_modules(dry_run=dry_run)
    api = api_command(settings, reload)
    vite = [npm_path(), "run", "dev"]
    print("$", " ".join(api), flush=True)
    print("$", " ".join(vite), flush=True)
    print(f"API:       http://{display_host(settings.api_host)}:{settings.api_port}", flush=True)
    print(f"Dashboard: http://{display_host(settings.frontend_host)}:{settings.frontend_port}", flush=True)
    if dry_run:
        return 0

    run = RunRecord(settings, "dev")
    api_process = vite_process = None
    try:
        api_process = spawn(api, env, ROOT)
        run.add("api", api_process)
        if not wait_for_api(settings.api_port, api_process):
            print("API exited before it was ready.", flush=True)
            return api_process.returncode or 1
        vite_process = spawn(vite, env, FRONTEND)
        run.add("vite", vite_process)
        while True:
            for process, name in ((api_process, "API"), (vite_process, "Vite")):
                code = process.poll()
                if code is not None:
                    print(f"{name} exited with {code}; stopping the other.", flush=True)
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        if api_process is not None and api_process.poll() is None:
            unload_models(settings, settings.api_port)
        return 0
    finally:
        if vite_process is not None:
            stop(vite_process)
        if api_process is not None:
            stop(api_process)
        run.close()


def start(settings, args: argparse.Namespace, command: str) -> int:
    if not args.dry_run and refuse_if_running(settings):
        return 1
    if args.db:
        if args.dry_run:
            print("$ docker compose up -d db", flush=True)
            print("$ alembic upgrade head", flush=True)
        else:
            start_db()
    install_stop_signals()
    env = child_env(settings, dev=command == "dev")
    if command == "serve":
        return serve(settings, env, reload=args.reload, dry_run=args.dry_run)
    return dev(settings, env, reload=args.reload, dry_run=args.dry_run)


def main() -> int:
    args = parse_args()
    settings = load_settings(args)

    if args.command == "status":
        return status(settings)
    if args.command == "stop":
        return stop_app(settings, keep_models=args.keep_models, dry_run=args.dry_run)
    if args.command == "restart":
        mode = read_run_file().get("command")
        mode = mode if mode in ("dev", "serve") else "dev"
        code = stop_app(settings, keep_models=args.keep_models, dry_run=args.dry_run)
        if code:
            return code
        return start(settings, args, mode)
    return start(settings, args, args.command)


if __name__ == "__main__":
    sys.exit(main())
