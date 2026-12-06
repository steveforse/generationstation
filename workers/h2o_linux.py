"""H2O-Lightning 4B on the desktop: H2O's own serve.sh (stock vLLM 0.30.0 and H2O's standard-library shim), run directly on
Linux or in WSL on Windows, since vLLM needs Linux. Used by decide_worker.py's "h2o_linux" engine.

It reads one-way (causal attention, TWO_WAY=0), the reading stock vLLM gives: H2O's v1.4.4 figures put it a little below
two-way (JevBench 202 against 206 of 231; Decision Index text 60.85 against 63.21). Two-way needs H2O's vLLM fork and waits
for per-request attention to reach mainline vLLM.

The server runs under the meeting notes' heartbeat watchdog, so it stops when the worker is stopped (the app terminates
workers, which a WSL process does not notice). vLLM starts through workers/linux_bin/vllm, which makes its port listen as soon
as it is bound: under WSL's mirrored networking a port bound but not listening for more than about a minute never receives
a connection, and vLLM binds minutes before it listens.

Config options (from runtimes.json, per preset; engine "h2o_linux"):
    distro         WSL distribution ("Ubuntu").
    model_dir      The h2o-lightning-4b folder (a Windows path; its serve.sh is run from WSL).
    vllm_env       The vLLM environment, as a WSL path ("~/ai/h2o-vllm/.venv").
    vllm_port      vLLM's port; shim_port the shim's (the worker talks to the shim).
    gpu_gib        What vLLM may hold on the card, in GiB (default 11.2: weights 8.6, the rest its cache); turned into vLLM's
                   share of the assigned card from its total memory (nvidia-smi).
    max_len        The longest prompt in tokens (default 40960, the model's).
    max_seqs       Requests vLLM batches at once (default 16; its 256 needs more state memory than the 4080 has left).
    graph_tokens   The largest step vLLM records as a CUDA graph (default 512: a much shorter start than H2O's 2048).
"""
import base64
import json
import mimetypes
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from meeting_notes_worker import WATCHDOG, Heartbeat, linux_path
from linux_step import WHERE, step_argv, step_env

LINUX_BIN = Path(__file__).resolve().parent / "linux_bin"


def quote(value):
    value = str(value)
    if value.startswith("~/"):
        return '"$HOME"/' + quote(value[2:])
    return "'" + value.replace("'", "'\\''") + "'"


def card_share(gpu, gib):
    """vLLM's --gpu-memory-utilization for `gib` on card `gpu` (nvidia-smi's index, the app's)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", str(gpu)],
                         capture_output=True, text=True, check=True).stdout
    return round(gib * 1024 / float(out.strip().splitlines()[0]), 3)


def data_url(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


class H2OServer:
    def __init__(self, config, log=print):
        options, self.log = config["options"], log
        self.vllm_port, self.shim_port = int(options.get("vllm_port", 8411)), int(options.get("shim_port", 8412))
        launch_dir = Path(config.get("launch_dir") or Path(config.get("config_path", ".")).parent)
        gpu = (config.get("gpus") or [1])[0]
        self.heartbeat = launch_dir / "h2o-heartbeat"
        watchdog = launch_dir / "h2o-watchdog.sh"
        watchdog.write_text(WATCHDOG, encoding="utf-8", newline="\n")
        self.heart = Heartbeat(self.heartbeat).__enter__()
        env = options.get("vllm_env", "~/ai/h2o-vllm/.venv")
        command = (f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; "
                   f"export VIRTUAL_ENV={quote(env)}; export PATH={quote(linux_path(LINUX_BIN))}:\"$VIRTUAL_ENV/bin:$PATH\"; "
                   f"TWO_WAY=0 GPU_UTIL={card_share(gpu, float(options.get('gpu_gib', 11.2)))} MAX_LEN={int(options.get('max_len', 40960))} "
                   f"CUDA_GRAPH_MAX_TOKENS={int(options.get('graph_tokens', 512))} "
                   f"VLLM_ARGS=\"--max-num-seqs {int(options.get('max_seqs', 16))}\" "
                   f"VLLM_PORT={self.vllm_port} PORT={self.shim_port} exec bash {quote(linux_path(Path(options['model_dir']) / 'serve.sh'))}")
        # a script file, not `bash -lc COMMAND`: wsl.exe has the command line expanded once more on the way in, which
        # empties $VIRTUAL_ENV and the like before the script sets them
        start = launch_dir / "h2o-start.sh"
        start.write_text("#!/usr/bin/env bash\n" + command + "\n", encoding="utf-8", newline="\n")
        argv = step_argv(options.get("distro", "Ubuntu"), "bash", linux_path(watchdog), linux_path(self.heartbeat),
                         "bash", "-l", linux_path(start))
        self.process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1, env=step_env())
        threading.Thread(target=self._forward, daemon=True).start()
        started, deadline = time.perf_counter(), time.time() + float(options.get("ready_seconds", 900))
        while not (self._ok(self.vllm_port, "/health") and self._ok(self.shim_port, "/v1/models")):
            if self.process.poll() is not None:
                raise RuntimeError("H2O-Lightning's server stopped while starting; see the log.")
            if time.time() > deadline:
                raise TimeoutError("H2O-Lightning's server did not start in time.")
            time.sleep(3)
        log(f"[worker] H2O-Lightning ready{WHERE} in {time.perf_counter() - started:.0f} s (one-way)")

    def _forward(self):
        for raw in self.process.stdout:
            line = raw.strip()
            if line and "\r" not in line and "it/s]" not in line and "Route:" not in line:
                self.log("[server] " + line[:300].encode("ascii", "replace").decode("ascii"))

    @staticmethod
    def _ok(port, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=4) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def decide(self, state, questions, images):
        """(answers, input tokens, milliseconds) for System One questions, through H2O's shim."""
        started = time.perf_counter()
        body = {"state": state, "questions": questions}
        if images:
            body["images"] = [data_url(path) for path in images]
        request = urllib.request.Request(f"http://127.0.0.1:{self.shim_port}/v1/systemone", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                answer = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"H2O-Lightning refused the question ({exc.code}): {detail}") from exc
        return answer["answers"], answer.get("usage", {}).get("input_tokens"), (time.perf_counter() - started) * 1000
