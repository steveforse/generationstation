"""Unlimited-SVG worker: Baidu's picture-to-SVG model on vLLM, run directly on Linux or in WSL on Windows (vLLM needs Linux). MIT licence.

The vLLM server runs under the meeting notes' heartbeat watchdog, so it stops when this worker is stopped. It listens on a Unix
socket inside WSL: vLLM's TCP port did not answer connections in this WSL (as for the meeting notes, 2026-11-23, and again
2026-12-01), so each job runs unlimited_svg_client.py in WSL, which talks to the socket, makes the SVG safe and fits it to the
picture. This file needs only Python's standard library.

Config options (from runtimes.json, per preset):
    distro      WSL distribution ("Ubuntu").
    server_dir  The folder with vLLM's .venv, as a WSL path ("~/ai/unlimited-svg").
    model_path  The Unlimited-SVG folder (baidu/Unlimited-SVG), as a WSL path.
    gpu_gib     What vLLM may hold on the card, in GiB (default 9.6: weights 6.2, the rest its cache and the picture encoder);
                turned into vLLM's share of the assigned card.
Inputs: picture ([{"path"}]), style ("drawing" | "photo"), looseness or photo_looseness (0-100, the temperature in hundredths;
    the form sends the one for the chosen style), max_tokens, seed.
"""
import json
import random
import subprocess
import threading
import time
from pathlib import Path

from gs_worker import THUMBNAIL, JobCancelled, serve
from h2o_linux import card_share, quote
from meeting_notes_worker import WATCHDOG, Heartbeat, linux_path
from linux_step import WHERE, step_argv, step_env

# The card's advice: low temperature for drawings, diagrams and charts (exact geometry and text), 0.5-0.8 for photos (fewer
# repeated loops, livelier strokes). Greedy for drawings, as the card's own examples run. Used when the form sends no looseness.
TEMPERATURE = {"drawing": 0.0, "photo": 0.6}
MAX_TOKENS = 30000  # the card's limit
CLIENT = Path(__file__).resolve().parent / "unlimited_svg_client.py"
SERVE = r"""cd {server_dir} || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1
# FlashInfer compiles any kernel it lacks on first use, one compiler per core; 32 at once took over 100 GiB of RAM (2026-12-01).
export MAX_JOBS=6
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"
rm -f {socket}
exec .venv/bin/vllm serve {model} --served-model-name Unlimited-SVG --trust-remote-code --uds {socket} \
  --no-enable-prefix-caching --mm-processor-cache-gb 0 --limit-mm-per-prompt '{{"image":1}}' \
  --max-model-len 32768 --max-num-seqs 1 --gpu-memory-utilization {util} \
  --compilation-config '{{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}}'
"""


class Server:
    def __init__(self, config, log=print):
        options, self.log = config["options"], log
        self.distro = options.get("distro", "Ubuntu")
        self.server_dir = options.get("server_dir", "~/ai/unlimited-svg")
        launch_dir = Path(config.get("launch_dir") or Path(config.get("config_path", ".")).parent)
        gpu = (config.get("gpus") or [0])[0]
        self.socket = f"/tmp/gs-unlimited-svg-{config.get('port', 0)}.sock"
        heartbeat = launch_dir / "svg-heartbeat"
        watchdog = launch_dir / "svg-watchdog.sh"
        watchdog.write_text(WATCHDOG, encoding="utf-8", newline="\n")
        script = launch_dir / "svg-serve.sh"
        script.write_text(SERVE.format(server_dir=quote(self.server_dir), gpu=gpu, socket=quote(self.socket),
                                       model=quote(options["model_path"]), util=card_share(gpu, float(options.get("gpu_gib", 9.6)))),
                          encoding="utf-8", newline="\n")
        self.heart = Heartbeat(heartbeat).__enter__()
        argv = step_argv(self.distro, "bash", linux_path(watchdog), linux_path(heartbeat), "bash", linux_path(script))
        self.process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1, env=step_env())
        threading.Thread(target=self._forward, daemon=True).start()
        started, deadline = time.perf_counter(), time.time() + float(options.get("ready_seconds", 900))
        while not self.ready():
            if self.process.poll() is not None:
                raise RuntimeError("Unlimited-SVG's server stopped while starting; see the log.")
            if time.time() > deadline:
                raise TimeoutError("Unlimited-SVG's server did not start in time.")
            time.sleep(3)
        self.log(f"[worker] Unlimited-SVG ready{WHERE} in {time.perf_counter() - started:.0f} s")

    def _forward(self):
        for raw in self.process.stdout:
            line = raw.strip()
            if line and "\r" not in line and "it/s]" not in line and "profile/s]" not in line:
                self.log("[server] " + line[:300].encode("ascii", "replace").decode("ascii"))

    def client(self, *args):
        """The command line that runs the client in WSL with vLLM's Python."""
        command = f"cd {quote(self.server_dir)} && exec .venv/bin/python -I {quote(linux_path(CLIENT))} " + " ".join(quote(a) for a in args)
        return step_argv(self.distro, "bash", "-c", command)

    def ready(self):
        return subprocess.run(self.client("health", self.socket), stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=60, check=False, env=step_env()).returncode == 0


def load(config, log=print):
    return Server(config, log)


def generate(server, inputs, job):
    style = inputs.get("style") or "drawing"
    looseness = inputs.get("photo_looseness" if style == "photo" else "looseness")
    temperature = looseness / 100 if isinstance(looseness, int) else TEMPERATURE[style]
    max_tokens = inputs.get("max_tokens") if isinstance(inputs.get("max_tokens"), int) else MAX_TOKENS
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    picture = Path(inputs["picture"][0]["path"])
    svg = job.output("drawing.svg", "image/svg+xml")
    preview = Path(job.dir) / THUMBNAIL
    cancel = Path(job.dir) / "cancel"
    cancel.unlink(missing_ok=True)
    job.report("Redrawing the picture as SVG")
    process = subprocess.Popen(server.client("convert", server.socket, linux_path(picture), linux_path(svg), linux_path(preview),
                                             str(temperature), str(max_tokens), str(seed), linux_path(cancel)),
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               encoding="utf-8", errors="replace", bufsize=1, env=step_env())
    result = None
    try:
        for line in process.stdout:
            try:
                message = json.loads(line)
            except ValueError:
                continue
            if "tokens" in message and not message.get("done"):
                try:
                    job.report(f"Drawing: {message['tokens']:,} tokens of SVG so far")
                except JobCancelled:
                    cancel.touch()  # the client stops reading, which makes vLLM abort the request
                    raise
            else:
                result = message
        process.wait(timeout=60)
    finally:
        if process.poll() is None:
            cancel.touch()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
        cancel.unlink(missing_ok=True)
    if not result or result.get("error"):
        detail = (result or {}).get("error") or process.stderr.read().strip()[-300:] or "no answer from the client"
        raise RuntimeError(f"Unlimited-SVG did not make a drawing: {detail}")
    if result.get("preview") and preview.exists():
        job.output(THUMBNAIL, "image/jpeg")  # written by the client; this records it
        job.details["thumbnail"] = THUMBNAIL
    job.detail(seed=seed, style=style, temperature=temperature, max_tokens=max_tokens, tokens=result["tokens"], width=result["width"],
               height=result["height"], elements=result["elements"], removed_unsafe=result["removed"])
    job.report(f"Done: {result['tokens']:,} tokens, {result['elements']:,} SVG elements in {result['seconds']:.0f} s")


if __name__ == "__main__":
    serve(load, generate)
