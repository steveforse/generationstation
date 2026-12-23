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

The worker also answers the OpenAI-style speech-to-text API on its own port, for tools on this computer (a voice assistant):
    POST /v1/audio/transcriptions  multipart form: file (audio), optional language and prompt  -> {"text", "language", "duration", "segments"}
    GET  /v1/models
16 kHz mono 16-bit WAV goes straight to the loaded model; anything else is converted with ffmpeg first. Nothing is kept: no job,
no history, no files once the answer is sent. One request at a time, shared with the page's jobs.

The app stops a worker by terminating it, which does not reach processes inside WSL, so the WSL server runs under the meeting
notes' heartbeat watchdog: it ends when this worker's heartbeat stops.
"""
import io
import json
import queue
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path

import transcript_files
from gs_worker import JobCancelled, serve
from meeting_notes_worker import WATCHDOG, Heartbeat, Worker, linux_path
from linux_step import ON_WINDOWS, WHERE, step_argv, step_env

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
        self.api_dir = launch_dir / "api"
        self.lock = threading.Lock()  # the model answers one request at a time; jobs and API calls take turns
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
        with self.lock:
            return self._request(payload, job)

    def _request(self, payload, job):
        if self.process.poll() is not None:
            raise RuntimeError("The speech model stopped. Stop it and start it again on the Models page.")
        self.process.stdin.write(json.dumps(payload) + "\n")
        self.process.stdin.flush()
        reply = self._wait(lambda r: r.get("id") == payload["id"], float(self.options.get("job_seconds", 7200)), job)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error") or "the transcription failed")
        return reply


def load(config, log=print):
    server = Server(config, log)
    warm(server)
    return server


def warm(server):
    """One second of silence through the model, so the first real request does not pay CUDA's start-up (about 3 s)."""
    server.api_dir.mkdir(parents=True, exist_ok=True)
    wav, out = server.api_dir / "warm.wav", server.api_dir / "warm.json"
    try:
        with wave.open(str(wav), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(16000)
            clip.writeframes(b"\x00\x00" * 16000)
        started = time.perf_counter()
        server.request({"id": "warm", "audio": linux_path(wav), "out": linux_path(out), "language": "auto", "terms": ""}, None)
        server.log(f"warmed up in {time.perf_counter() - started:.1f} s")
    except Exception as exc:  # noqa: BLE001 - a failed warm-up only costs the first request its time
        server.log(f"warm-up skipped: {exc}")
    finally:
        wav.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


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


API_PATHS = ("/v1/audio/transcriptions", "/audio/transcriptions")


def form_fields(body):
    """The fields of a multipart/form-data body, {name: bytes}. The boundary is read from the body's first line, since the
    worker's API hook is given the body alone."""
    first, _, _ = body.partition(b"\r\n")
    if not first.startswith(b"--") or len(first) < 3:
        raise ValueError("Send the audio as multipart/form-data with a `file` field.")
    fields = {}
    for part in body.split(first)[1:]:
        if part.startswith(b"--"):
            break
        head, _, value = part.partition(b"\r\n\r\n")
        disposition = next((line for line in head.decode("utf-8", "replace").split("\r\n") if line.lower().startswith("content-disposition")), "")
        name = next((item.split("=", 1)[1].strip().strip('"') for item in disposition.split(";") if item.strip().startswith("name=")), None)
        if name:
            fields[name] = value[:-2] if value.endswith(b"\r\n") else value
    return fields


def ready_wav(data):
    """Whether audio bytes are already what the model reads: 16 kHz mono 16-bit PCM WAV."""
    try:
        with wave.open(io.BytesIO(data)) as clip:
            return clip.getframerate() == 16000 and clip.getnchannels() == 1 and clip.getsampwidth() == 2
    except (wave.Error, EOFError):
        return False


def convert(server, source, wav):
    """Any audio to 16 kHz mono WAV: ffmpeg run directly here, or in WSL on Windows (the helper's watchdog step, slower to start)."""
    if not ON_WINDOWS:
        subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le", str(wav)], capture_output=True, timeout=120, check=False)
        return
    server.helper.linux(f"ffmpeg -nostdin -hide_banner -loglevel error -y -i {quote(linux_path(source))} -vn -ac 1 -ar 16000 "
                        f"-c:a pcm_s16le {quote(linux_path(wav))} && echo '{{\"ok\": true}}'", None, timeout=120)


def error(status, message):
    return status, {"error": {"message": message}}


def api(server, method, path, body):
    """The OpenAI-style speech-to-text API (see the module notes): (status, payload), or None for a path that is not its."""
    path = path.split("?", 1)[0].rstrip("/")
    if path in ("/v1/models", "/models") and method == "GET":
        engine = server.engine if server is not None else "loading"
        return 200, {"object": "list", "data": [{"id": engine, "object": "model", "owned_by": "generationstation"}]}
    if path not in API_PATHS:
        return None
    if method != "POST":
        return error(405, "Use POST.")
    if server is None:
        return error(503, "The speech model is still loading.")
    try:
        fields = form_fields(body or b"")
    except ValueError as exc:
        return error(400, str(exc))
    audio = fields.get("file")
    if not audio:
        return error(400, "Send the audio in a `file` field.")
    language = (fields.get("language") or b"auto").decode("utf-8", "replace").strip() or "auto"
    terms = (fields.get("prompt") or b"").decode("utf-8", "replace").strip()[:500]
    server.api_dir.mkdir(parents=True, exist_ok=True)
    name = uuid.uuid4().hex
    wav, out = server.api_dir / f"{name}.wav", server.api_dir / f"{name}.json"
    try:
        if ready_wav(audio):
            wav.write_bytes(audio)
        else:
            source = server.api_dir / f"{name}.upload"
            source.write_bytes(audio)
            try:
                convert(server, source, wav)
            finally:
                source.unlink(missing_ok=True)
            if not wav.exists():
                return error(400, "That file could not be read as audio.")
        seconds = max(0.0, (wav.stat().st_size - 44) / 32000)
        if seconds < 0.2:
            server.log(f"API: {seconds:.2f} s of audio, too short to write down")
            return 200, {"text": "", "language": None, "duration": round(seconds, 2), "segments": []}
        started = time.perf_counter()
        reply = server.request({"id": name, "audio": linux_path(wav), "out": linux_path(out), "language": language, "terms": terms}, None)
        segments = json.loads(out.read_text(encoding="utf-8"))
        words = sum(len(segment.get("text", "").split()) for segment in segments)
        server.log(f"API: {seconds:.1f} s of audio, {words} words, in {(time.perf_counter() - started) * 1000:.0f} ms")
    finally:
        wav.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
    text = " ".join(segment["text"] for segment in segments if segment.get("text"))
    return 200, {"text": text, "language": reply.get("language"), "duration": round(seconds, 2), "segments": segments}


if __name__ == "__main__":
    serve(load, generate, api=api)
