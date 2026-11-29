#!/usr/bin/env python3
"""Start the Generation Station API and frontend.

Run with the host's Python (on Windows, backend/.venv/Scripts/python.exe):

    python bin/gs.py            # dev: API + Vite with hot reload (default)
    python bin/gs.py serve      # build frontend/dist, then serve it from the API
    python bin/gs.py --help

Bind addresses and ports come from .env (GS_API_HOST, GS_API_PORT,
GS_FRONTEND_HOST, GS_FRONTEND_PORT); the flags override them.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
IS_WINDOWS = os.name == "nt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Start the Generation Station API and frontend.",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("dev", "serve"),
        default="dev",
        help="dev (API + Vite, the default) or serve (built dist + API)",
    )
    parser.add_argument("--api-host", help="API bind address (default GS_API_HOST or 127.0.0.1)")
    parser.add_argument("--api-port", type=int, help="API port (default GS_API_PORT or 8000)")
    parser.add_argument("--frontend-host", help="Vite bind address (default GS_FRONTEND_HOST or localhost)")
    parser.add_argument("--frontend-port", type=int, help="Vite port (default GS_FRONTEND_PORT or 5173)")
    parser.add_argument("--reload", action="store_true", help="reload the API when Python files change")
    parser.add_argument("--db", action="store_true", help="start PostgreSQL and apply migrations first")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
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


def spawn(command: list[str], env: dict[str, str], cwd: Path) -> subprocess.Popen:
    kwargs = {}
    if IS_WINDOWS:
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    return subprocess.Popen(command, cwd=cwd, env=env, **kwargs)


def stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if IS_WINDOWS:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)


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


def serve(settings, env: dict[str, str], *, reload: bool, dry_run: bool) -> int:
    ensure_node_modules(dry_run=dry_run)
    run_npm(["run", "build"], dry_run=dry_run)
    command = api_command(settings, reload)
    print("$", " ".join(command), flush=True)
    print(f"Dashboard: http://{display_host(settings.api_host)}:{settings.api_port}", flush=True)
    if dry_run:
        return 0
    return subprocess.call(command, cwd=ROOT, env=env)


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

    api_process = spawn(api, env, ROOT)
    vite_process = None
    try:
        if not wait_for_api(settings.api_port, api_process):
            print("API exited before it was ready.", flush=True)
            return api_process.returncode or 1
        vite_process = spawn(vite, env, FRONTEND)
        while True:
            for process, name in ((api_process, "API"), (vite_process, "Vite")):
                code = process.poll()
                if code is not None:
                    print(f"{name} exited with {code}; stopping the other.", flush=True)
                    return code
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        if vite_process is not None:
            stop(vite_process)
        stop(api_process)


def main() -> int:
    args = parse_args()
    settings = load_settings(args)

    if args.db:
        if args.dry_run:
            print("$ docker compose up -d db", flush=True)
            print("$ alembic upgrade head", flush=True)
        else:
            start_db()

    env = child_env(settings, dev=args.command == "dev")
    if args.command == "serve":
        return serve(settings, env, reload=args.reload, dry_run=args.dry_run)
    return dev(settings, env, reload=args.reload, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
