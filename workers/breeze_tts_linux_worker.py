"""Breeze TTS 2 (BreezeBlue) speech worker for the Linux desktop (or Windows, through WSL): BreezeBlue's own
streaming server (breeze_infer.api), which Breeze's code needs (Linux only). BreezeBlue Research and Non-Commercial License: research and personal use only.

The server runs under the meeting notes' heartbeat watchdog, so it stops when this worker is stopped (the app terminates
workers, which a WSL process does not notice). It needs only Python's standard library.

Config options (from runtimes.json, per preset):
    distro        WSL distribution ("Ubuntu").
    server_dir    The breeze-tts checkout with its .venv, as a WSL path ("~/ai/breeze-tts").
    model_path    The Breeze-TTS-2 folder, as a WSL path.
    server_port   The server's port (WSL forwards it to Windows' 127.0.0.1).
    fast          true: Breeze's --fast-all (CUDA graphs and compilation for every stage; about 14.4 GiB instead of 7.7,
                  and a longer start).
    check_python  Optional: python.exe of an environment with transformers and soundfile, to write down what a voice
    check_model   sample says when it is left empty (a Whisper folder; openai/whisper-base.en runs on the CPU, English only).
Inputs: mode ("design" | "clone"), prompt, voice (design: the description; clone: an optional direction),
    sample ([{"path"}], clone), sample_text (clone, optional), seed.
"""
import json
import random
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from gs_worker import JobCancelled, serve
from meeting_notes_worker import WATCHDOG, Heartbeat, linux_path
from linux_step import WHERE, step_argv, step_env

CFG_SCALE = 4  # BreezeBlue's card: 4 strengthens instruction-following (the Mac worker's value too)
# A plain clone (no direction) has no negative prompt in Breeze's template, so the server refuses any scale but 1.
PLAIN_CLONE_CFG = 1


def quote(value):
    value = str(value)
    if value.startswith("~/"):
        return '"$HOME"/' + quote(value[2:])
    return "'" + value.replace("'", "'\\''") + "'"


def multipart(fields, files):
    """A multipart/form-data body: fields {name: text}, files {name: path}."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    for name, path in files.items():
        path = Path(path)
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'
                     f'Content-Type: application/octet-stream\r\n\r\n'.encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class Server:
    def __init__(self, config, log=print):
        options, self.log = config["options"], log
        self.port = int(options.get("server_port", 7860))
        launch_dir = Path(config.get("launch_dir") or Path(config.get("config_path", ".")).parent)
        gpu = (config.get("gpus") or [0])[0]
        self.heartbeat = launch_dir / "breeze-heartbeat"
        watchdog = launch_dir / "breeze-watchdog.sh"
        watchdog.write_text(WATCHDOG, encoding="utf-8", newline="\n")
        self.heart = Heartbeat(self.heartbeat).__enter__()
        fast = "--fast-all" if options.get("fast") else "--no-fast-all"
        # fast: through breeze_fast_launch.py, which unfreezes Breeze's warm-up profile so plain clones work
        entry = (quote(linux_path(Path(__file__).resolve().parent / "breeze_fast_launch.py")) if options.get("fast")
                 else "-m breeze_infer.api")
        command = (f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1; "
                   f"cd {quote(options.get('server_dir', '~/ai/breeze-tts'))} && exec .venv/bin/python {entry} "
                   f"{quote(options['model_path'])} --host 127.0.0.1 --port {self.port} {fast}")
        argv = step_argv(options.get("distro", "Ubuntu"), "bash", linux_path(watchdog), linux_path(self.heartbeat),
                         "bash", "-lc", command)
        self.process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1, env=step_env())
        threading.Thread(target=self._forward, daemon=True).start()
        started, deadline = time.perf_counter(), time.time() + float(options.get("ready_seconds", 900))
        while not self.ready():
            if self.process.poll() is not None:
                raise RuntimeError("Breeze's server stopped while starting; see the log.")
            if time.time() > deadline:
                raise TimeoutError("Breeze's server did not start in time.")
            time.sleep(2)
        self.log(f"[worker] Breeze TTS 2 ready{WHERE} in {time.perf_counter() - started:.0f} s ({fast})")

    def _forward(self):
        for raw in self.process.stdout:
            line = raw.strip()
            if line and "\r" not in line and "it/s]" not in line:
                self.log("[server] " + line[:300].encode("ascii", "replace").decode("ascii"))

    def ready(self):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=4) as response:
                self.rate = int(json.loads(response.read()).get("sample_rate") or 24000)
                return True
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def speak(self, fields, sample=None, job=None):
        """Raw 16-bit mono PCM for one request; reads the stream in pieces so a cancel stops it."""
        body, content_type = multipart({k: str(v) for k, v in fields.items() if v is not None},
                                       {"ref_audio": sample} if sample else {})
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/audio/speech", data=body,
                                         headers={"Content-Type": content_type})
        pcm = bytearray()
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                self.rate = int(response.headers.get("X-Sample-Rate") or self.rate)
                while chunk := response.read(48000):
                    pcm += chunk
                    if job is not None and job.cancel_requested:
                        raise JobCancelled()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(f"Breeze refused the request ({exc.code}): {detail}") from exc
        return bytes(pcm)


def load(config, log=print):
    options = config["options"]
    server = Server(config, log)
    server.checker = None
    if options.get("check_python") and options.get("check_model"):
        from fish_drama3_worker import Checker
        try:
            server.checker = Checker(options["check_python"], options["check_model"],
                                     Path(config.get("launch_dir") or "."), log)
        except (OSError, RuntimeError, ValueError) as exc:
            log(f"[worker] the transcriber for voice samples could not start ({exc})")
    return server


def generate(server, inputs, job):
    seed = inputs.get("seed")
    seed = seed if isinstance(seed, int) else random.randrange(1, 2**31)
    mode = inputs.get("mode") or "design"
    voice = (inputs.get("voice") or "").strip()
    cfg = PLAIN_CLONE_CFG if mode == "clone" and not voice else CFG_SCALE
    fields = {"text": inputs["prompt"], "cfg_scale": cfg, "seed": seed, "instruction": voice or None}
    sample = None
    if mode == "clone":
        sample = inputs["sample"][0]["path"]
        transcript = (inputs.get("sample_text") or "").strip()
        if not transcript:
            if server.checker is None:
                raise ValueError("Type what is said in the voice sample (no transcriber is set up).")
            job.report("Listening to the voice sample and writing down what it says")
            transcript = server.checker.heard(Path(sample).read_bytes()).strip()
            if not transcript:
                raise ValueError("No words were heard in the voice sample; type what it says.")
        fields["ref_text"] = transcript
    job.report("Speaking")
    pcm = server.speak(fields, sample, job)
    if not pcm:
        raise RuntimeError("The model produced no audio.")
    path = job.output(f"speech-{seed}.wav", "audio/wav")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(server.rate)
        out.writeframes(pcm)
    seconds = len(pcm) / 2 / server.rate
    job.detail(seed=seed, mode=mode, audio_seconds=round(seconds, 1), voice=voice or None)
    job.report(f"Done: {seconds:.0f} seconds of speech, seed {seed}")


if __name__ == "__main__":
    serve(load, generate)
