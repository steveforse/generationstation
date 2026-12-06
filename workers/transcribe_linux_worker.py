"""Speech-to-text worker for the desktop: Qwen3-ASR, Whisper and Parakeet with CUDA on Linux (directly, or in WSL on Windows).
Runs in the backend's environment; the model runs in its own Linux environment (workers/transcribe_step.py serve), loaded once when the model starts and kept
until it stops, so a job only pays for the transcription. The files a job writes are the Mac worker's
(workers/transcribe_mlx_worker.py): transcript.md, .txt, .json, and .srt and .vtt when the lines have times.

Config options (from runtimes.json, per preset):
    engine       qwen3_asr | whisper | parakeet
    model_dir    the model, as a WSL path (Parakeet: its .nemo file)
    python       the WSL environment's python (the qwen-asr one for Qwen3-ASR and Whisper, the NeMo one for Parakeet)
    distro       the WSL distribution (default Ubuntu)

Inputs: recording ([{"path"}], audio or video), language ("auto" or a name; Qwen3-ASR and Whisper), terms (names and words to
expect; not Parakeet).

The app stops a worker by terminating it, which does not reach processes inside WSL, so the WSL server runs under the meeting
notes' heartbeat watchdog: it ends when this worker's heartbeat stops.
"""
import json
import queue
import subprocess
import threading
import time
from pathlib import Path

import transcript_files
from gs_worker import JobCancelled, serve
from meeting_notes_worker import WATCHDOG, Heartbeat, Worker, linux_path
from linux_step import WHERE, step_argv, step_env

MIMES = {"transcript.md": "text/markdown", "transcript.txt": "text/plain", "transcript.srt": "application/x-subrip", "transcript.vtt": "text/vtt"}
ENGINES = ("qwen3_asr", "whisper", "parakeet")
STEP = Path(__file__).with_name("transcribe_step.py")
# The meeting notes' watchdog, with the step's stdin kept: bash gives a background job /dev/null otherwise, and the server reads its
# requests from stdin.
SERVER_WATCHDOG = WATCHDOG.replace('setsid "$@" &', 'setsid "$@" <&0 &')
assert SERVER_WATCHDOG != WATCHDOG


def quote(value):
    return "'" + str(value).replace("'", "'\\''") + "'"


class Server:
    """The model loaded once in WSL, answering one JSON request a line."""

    def __init__(self, config, log=print):
        self.helper = Worker(config, log)  # its watchdog script, WSL path rules and ffmpeg step
        self.options, self.log = self.helper.options, log
        self.engine = self.options.get("engine")
        if self.engine not in ENGINES:
            raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
        launch_dir = Path(config.get("launch_dir") or ".")
        self.heartbeat = launch_dir / "transcribe-heartbeat"
        watchdog = launch_dir / "transcribe-watchdog.sh"
        watchdog.write_text(SERVER_WATCHDOG, encoding="utf-8", newline="\n")
        self.heart = Heartbeat(self.heartbeat).__enter__()
        gpu = self.helper.gpus[0]
        command = (f"export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1;"
                   f"{quote(self.options['python'])} {quote(linux_path(STEP))} serve {self.engine} {quote(self.options['model_dir'])}")
        argv = step_argv(self.helper.distro, "bash", linux_path(watchdog), linux_path(self.heartbeat), "bash", "-lc", command)
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        encoding="utf-8", errors="replace", bufsize=1, env=step_env())
        self.replies: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        ready = self._wait(lambda reply: "ready" in reply, float(self.options.get("ready_seconds", 600)))
        if not ready.get("ready"):
            raise RuntimeError(ready.get("error") or "the speech model did not load")
        self.log(f"{self.engine} loaded{WHERE} in {ready.get('seconds')} s")

    def _read(self):
        for raw in self.process.stdout:
            line = raw.strip()
            if line.startswith("{"):
                try:
                    self.replies.put(json.loads(line))
                    continue
                except ValueError:
                    pass
            if line and "\r" not in line and "it/s]" not in line:  # progress bars are noise in the log
                self.log("[server] " + line[:300].encode("ascii", "replace").decode("ascii"))
        self.replies.put({"ok": False, "ready": False, "error": "the speech model's process ended"})

    def _wait(self, match, timeout, job=None):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if job is not None and job.cancel_requested:
                raise JobCancelled()
            try:
                reply = self.replies.get(timeout=1)
            except queue.Empty:
                continue
            if match(reply) or reply.get("error"):
                return reply
        raise TimeoutError("the speech model did not answer in time")

    def request(self, payload, job):
        if self.process.poll() is not None:
            raise RuntimeError("The speech model stopped. Stop it and start it again on the Models page.")
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        reply = self._wait(lambda r: r.get("id") == payload["id"], float(self.options.get("job_seconds", 7200)), job)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error") or "the transcription failed")
        return reply


def load(config, log=print):
    return Server(config, log)


def generate(server, inputs, job):
    started = time.perf_counter()
    recording = (inputs.get("recording") or [None])[0]
    if not recording:
        raise ValueError("Add a recording.")
    work = job.dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    wav = work / "audio.wav"
    job.report("Preparing the audio")
    server.helper.linux(f"ffmpeg -nostdin -hide_banner -loglevel error -y -i {quote(linux_path(recording['path']))} -vn -ac 1 -ar 16000 -c:a pcm_s16le "
                      f"{quote(linux_path(wav))} && echo '{{\"ok\": true}}'", job)
    seconds = wav.stat().st_size / 32000  # 16-bit mono at 16 kHz
    if seconds < 0.2:
        raise ValueError("That file has no sound to write down.")
    terms = ", ".join(term.strip() for term in (inputs.get("terms") or "").replace("\n", ",").split(",") if term.strip())
    job.report("Listening")
    out = work / "segments.json"
    reply = server.request({"id": job.job_id, "audio": linux_path(wav), "out": linux_path(out), "language": inputs.get("language") or "auto",
                            "terms": terms}, job)
    segments = json.loads(out.read_text(encoding="utf-8"))
    if not any(segment.get("text") for segment in segments):
        raise ValueError("No speech was found in that recording.")
    job.report("Writing the transcript")
    files = transcript_files.render(segments)
    for name, text in files.items():
        job.output(name, MIMES[name]).write_text(text, encoding="utf-8")
    text = " ".join(segment["text"] for segment in segments)
    language = reply.get("language") or inputs.get("language") or "auto"
    record = {"engine": server.engine, "language": language, "audio_seconds": round(seconds, 1),
              "terms": [term for term in terms.split(", ") if term], "text": text, "segments": segments}
    job.output("transcript.json", "application/json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
    job.detail(engine=server.engine, audio_seconds=round(seconds, 1), words=len(text.split()), language=language,
               times="yes" if "transcript.srt" in files else "no", peak_gib=reply.get("peak_gib"))
    for leftover in work.iterdir():
        leftover.unlink(missing_ok=True)
    work.rmdir()
    job.report(f"Done in {time.perf_counter() - started:.0f} s: {len(text.split())} words from {seconds / 60:.1f} minutes of audio")


if __name__ == "__main__":
    serve(load, generate)
