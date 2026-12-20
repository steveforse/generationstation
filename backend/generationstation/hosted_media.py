"""Transcription and speech on a hosted provider (Groq's Whisper and Orpheus, OpenAI's whisper-1 and tts-1, a LiteLLM gateway's audio
models), offered on the Transcription and Speech pages and through the chat's `transcribe` and `speak` tools next to the local models.

Nothing runs on this computer for them, so they have no start or stop: a model the person ticked on the Hosted tab is ready while its
provider answers. A job is sent from a thread of the backend to the provider's OpenAI-style `/audio/transcriptions` or `/audio/speech`
and its files are written like a local model's, so the result rail, the job history and the chat treat them the same. The recording or
the text goes to the provider: the pages and the tool say so. Meeting notes never use these models.
"""
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

from .plugins.base import InputSpec, ModeSpec, RuntimePlugin
from .plugins.speech import Cues, Direction, SpeechInfo
from .plugins.speech_to_text import LANGUAGES
from .plugins.transcribe import TranscribeInfo
from .plugins.worker import WORKERS_DIR
from .providers import USER_AGENT

# The free plan's limit on an uploaded recording at Groq (25 MB; 100 MB on the paid plan). OpenAI's is the same.
MAX_UPLOAD = 25 * 1024 * 1024
# Orpheus takes 200 characters a request: longer text is sent in parts at sentence ends and the takes joined.
PART_CHARS = 200
MAX_TEXT = 1000
TIMEOUT = 300
WHISPER_CODES = {"English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it", "Portuguese": "pt", "Dutch": "nl", "Polish": "pl",
                 "Russian": "ru", "Japanese": "ja", "Korean": "ko", "Chinese": "zh", "Arabic": "ar", "Hindi": "hi", "Turkish": "tr",
                 "Vietnamese": "vi", "Swedish": "sv", "Czech": "cs", "Greek": "el"}
MIMES = {"transcript.md": "text/markdown", "transcript.txt": "text/plain", "transcript.srt": "application/x-subrip", "transcript.vtt": "text/vtt"}

# The voices of the speech models whose providers publish them (a model not listed here takes a voice name typed in).
VOICES = {
    "canopylabs/orpheus-v1-english": ("autumn", "diana", "hannah", "austin", "daniel", "troy"),
    "canopylabs/orpheus-arabic-saudi": ("abdullah", "fahad", "sultan", "lulwa", "noura", "aisha"),
    "tts-1": ("alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"),
    "tts-1-hd": ("alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"),
    "gpt-4o-mini-tts": ("alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer", "verse"),
}
# Bracketed directions in the text (Groq: the English Orpheus only; any short description works).
CUES = {"canopylabs/orpheus-v1-english": Cues(
    open="[", close="]", kind="emotion", open_vocabulary=True, examples=["[cheerful]", "[whisper]", "[deadpan]", "[sarcastic]", "[dramatic]"],
    text="Write a direction of a word or two in square brackets before the words it is for; the model ignores ones it does not know.")}


def _transcript_files():
    """workers/transcript_files.py (pure Python), which the local transcription models write their files with."""
    if str(WORKERS_DIR) not in sys.path:
        sys.path.append(str(WORKERS_DIR))
    import transcript_files
    return transcript_files


class HostedRuntime:
    """A hosted transcription or speech model as the pages, the job history and the chat tools see a model: a name and what it is for,
    no process, presets or memory."""

    def __init__(self, model_id, provider_id, provider_name, model, workload):
        self.id, self.provider_id, self.provider_name, self.model, self.workload = model_id, provider_id, provider_name, model, workload
        self.name = f"{model.rsplit('/', 1)[-1]} ({provider_name})"
        self.kind = "hosted_transcribe" if workload == "transcription" else "hosted_speech"
        self.description = (f"Hosted by {provider_name}: the {'recording' if workload == 'transcription' else 'text'} is sent there, so do not "
                            "use it for work data unless the provider is your work gateway.")
        self.license = self.quality = None
        self.rankings, self.presets = [], {}
        self.assistant, self.port, self.host, self.default_preset = False, 0, "", ""


class HostedTranscribePlugin(RuntimePlugin):
    kind = "hosted_transcribe"
    title = "Hosted transcription"
    output_kind = "document"
    make_label = "Transcribe"
    result_noun = "transcript"
    inputs = {
        "recording": InputSpec(label="Recording", kind="files", accept=("audio", "video"), max_count=1, required=True,
                               help="An audio or video file of at most 25 MB. It is sent to the provider, not kept on this computer only."),
        "language": InputSpec(label="Language", kind="choice", options=("auto", *LANGUAGES), default="auto", option_labels={"auto": "Detect it"},
                              help="The language spoken. Detecting it works for most recordings; name it when the start is quiet or mixes languages."),
        "terms": InputSpec(label="Words to expect", kind="textarea", max_length=500, placeholder="Zephyrine, Priya Raman, Q3 roadmap",
                           help="Optional: names, product names and jargon that come up, separated by commas, so they are spelled right."),
    }
    transcribe = TranscribeInfo(
        guidance="Runs on the provider, so nothing loads here; the recording is sent there and may be at most 25 MB. Words to expect steer the spelling.",
        times="lines", speakers="none", checked_minutes=1, roles={"": {"recording": "recording", "language": "language", "terms": "terms"}})

    def check_inputs(self, mode, values, files):
        return []


class HostedSpeechPlugin(RuntimePlugin):
    """One per model, since the voices and the directions differ."""
    kind = "hosted_speech"
    title = "Hosted speech"
    output_kind = "audio"
    make_label = "Make speech"  # like the local speech models; without it the page names an audio result a song
    result_noun = "recording"

    def __init__(self, model):
        voices = VOICES.get(model) or VOICES.get(model.rsplit("/", 1)[-1])
        voice = (InputSpec(label="Voice", kind="choice", options=voices, default=voices[0], option_labels={v: v.capitalize() for v in voices},
                           help="One of the model's own voices.") if voices else
                 InputSpec(label="Voice", kind="text", required=True, max_length=40, help="The name of one of the model's voices, as its provider lists them."))
        cues = CUES.get(model)
        self.modes = {"builtin": ModeSpec(label="Built-in voice", help="Speak with one of the model's own voices.", inputs={
            "text": InputSpec(label="Text", kind="textarea", required=True, max_length=MAX_TEXT,
                              help=f"The words to say, at most {MAX_TEXT} characters. They are sent to the provider."),
            "voice": voice})}
        self.speech = SpeechInfo(voices={"builtin": "builtin"}, roles={"builtin": {"text": "text", "builtin_voice": "voice"}}, direction=Direction(
            text=("Runs on the provider. Direct it with bracketed words in the text." if cues else "Runs on the provider. It reads the text as written: it takes no direction."),
            cues=cues))


TRANSCRIBE = HostedTranscribePlugin()


def parts(text, limit=PART_CHARS):
    """The text in pieces of at most `limit` characters, cut at sentence ends, else at spaces."""
    out, current = [], ""
    for piece in re.split(r"(?<=[.!?;:])\s+", text.strip()):
        while len(piece) > limit:
            cut = piece.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            if current:
                out.append(current)
                current = ""
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if current and len(current) + 1 + len(piece) > limit:
            out.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        out.append(current)
    return [part for part in out if part]


def join_wavs(takes):
    """(one WAV from takes of the same format, its length in seconds). The header is written afresh: a streamed take may give no length."""
    frames, params = [], None
    for take in takes:
        with wave.open(io.BytesIO(take)) as reader:
            if params is None:
                params = reader.getparams()
            elif reader.getparams()[:3] != params[:3]:
                raise ValueError("The provider sent the parts in different formats.")
            frames.append(reader.readframes(2**31 - 1))
    if params is None:
        raise ValueError("The provider sent no audio.")
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(params.nchannels)
        writer.setsampwidth(params.sampwidth)
        writer.setframerate(params.framerate)
        for chunk in frames:
            writer.writeframes(chunk)
    seconds = sum(len(chunk) for chunk in frames) / (params.nchannels * params.sampwidth * params.framerate)
    return out.getvalue(), seconds


def _error(exc, provider):
    """What a failed request means, in plain words, with the provider's own message when it gives one (terms to accept, a limit)."""
    if isinstance(exc, urllib.error.HTTPError):
        try:
            message = json.loads(exc.read().decode("utf-8", errors="replace")).get("error", {}).get("message")
        except (ValueError, AttributeError, OSError):
            message = None
        if exc.code in (401, 403) and not message:
            message = "Check the token."
        if exc.code == 429:
            message = (message or "") + " This is the provider's rate limit: wait a little and try again."
        return f"{provider} answered {exc.code}." + (f" {message.strip()}" if message else "")
    return f"{provider} could not be reached."


class HostedMedia:
    """The hosted transcription and speech models that are offered, and their jobs."""

    def __init__(self, providers, store, output_root, opener=None):
        self.providers, self.store = providers, store
        self.output_root = Path(output_root)
        self.opener = opener or urllib.request.urlopen
        self.lock = threading.Lock()
        self.active: dict[str, dict] = {}  # job id -> {"cancel": bool}

    @staticmethod
    def is_hosted(model_id):
        return ":" in (model_id or "")

    def runtimes(self):
        """{model id: HostedRuntime} for the ticked transcription and speech models of the providers that answer."""
        out = {}
        for provider_id, model, output in self.providers.media() if self.providers else []:
            model_id = f"{provider_id}:{model}"
            out[model_id] = HostedRuntime(model_id, provider_id, self.providers.configs[provider_id].name, model, output)
        return out

    def find(self, model_id):
        """The HostedRuntime of a configured, ticked transcription or speech model (whether its provider answers now or not), or None."""
        provider_id, _, model = (model_id or "").partition(":")
        if not self.providers or not model:
            return None
        endpoint = self.providers.endpoint(provider_id, model)
        output = self.providers.output(provider_id, model) if endpoint else None
        if output not in ("transcription", "speech"):
            return None
        return HostedRuntime(model_id, provider_id, endpoint[0], model, output)

    @staticmethod
    def plugin(runtime):
        return TRANSCRIBE if runtime.workload == "transcription" else HostedSpeechPlugin(runtime.model)

    def describe(self, runtime):
        """The model as a catalog entry for the browser (describe_runtime's shape), with kind "hosted"."""
        plugin = self.plugin(runtime)
        fields = lambda specs: [{"key": key, **spec.model_dump()} for key, spec in specs.items()]
        generation = {"output_kind": plugin.output_kind, "inputs": fields(plugin.inputs), "make_label": plugin.make_label, "result_noun": plugin.result_noun,
                      "modes": [{"key": key, "label": mode.label, "help": mode.help, "inputs": fields(mode.inputs), "output_kind": plugin.output_kind}
                                for key, mode in plugin.modes.items()],
                      "timings": [], "speech": plugin.speech.model_dump() if plugin.speech else None, "image": None, "music": None, "sound": None, "video": None,
                      "transcribe": plugin.transcribe.model_dump() if plugin.transcribe else None}
        return {"id": runtime.id, "kind": "hosted", "plugin": plugin.title, "name": runtime.name, "description": runtime.description,
                "workload": runtime.workload, "port": 0, "bind": None, "default_preset": "", "max_gpus": None, "presets": {}, "generation": generation,
                "chat": False, "assistant": False, "license": None, "quality": None, "rankings": [], "last_launch": None,
                "provider": runtime.provider_name}

    # ----- jobs ---------------------------------------------------------------------------------

    def folder(self, job_id):
        return self.output_root / job_id

    def start(self, runtime, job_id, inputs):
        """Send a job from a thread. The job's record already exists; the thread moves it on."""
        endpoint = self.providers.endpoint(runtime.provider_id, runtime.model)
        if endpoint is None:
            raise RuntimeError(f"{runtime.name} is no longer set up.")
        if runtime.workload == "transcription":
            size = Path(inputs["recording"][0]["path"]).stat().st_size
            if size > MAX_UPLOAD:
                raise RuntimeError(f"The recording is {size / 1024 / 1024:.0f} MB; {runtime.provider_name} takes at most 25 MB. Use a shorter or smaller file "
                                   "(an audio-only copy is much smaller than a video).")
        with self.lock:
            self.active[job_id] = {"cancel": False}
        threading.Thread(target=self._run, args=(runtime, endpoint, job_id, inputs), name=f"hosted-{job_id[:8]}", daemon=True).start()

    def running(self, job_id):
        with self.lock:
            return job_id in self.active

    def cancel(self, job_id):
        """Stop waiting for a job: the provider may still finish it, but its result is dropped."""
        with self.lock:
            if job_id in self.active:
                self.active[job_id]["cancel"] = True
        return self.store.update_job(job_id, status="cancelled", progress="Cancelled")

    def _cancelled(self, job_id):
        with self.lock:
            return self.active.get(job_id, {}).get("cancel", True)

    def _run(self, runtime, endpoint, job_id, inputs):
        provider, api, key_env, environ = endpoint
        started = time.perf_counter()
        try:
            headers = {"User-Agent": USER_AGENT}
            if key_env:
                key = environ.get(key_env, "")
                if not key:
                    raise RuntimeError(f"{provider} needs the environment variable {key_env} where the backend is started.")
                headers["Authorization"] = f"Bearer {key}"
            self.store.update_job(job_id, status="running", progress=f"Sending to {provider}")
            folder = self.folder(job_id)
            folder.mkdir(parents=True, exist_ok=True)
            if runtime.workload == "transcription":
                outputs, details, done = self._transcribe(runtime, api, headers, inputs, folder, job_id)
            else:
                outputs, details, done = self._speak(runtime, api, headers, inputs, folder, job_id)
            if self._cancelled(job_id):
                return
            self.store.update_job(job_id, status="done", progress=f"Done in {time.perf_counter() - started:.0f} s: {done}", outputs=outputs,
                                  details={**details, "provider": provider})
        except (urllib.error.URLError, OSError) as exc:
            if not self._cancelled(job_id):
                self.store.update_job(job_id, status="failed", progress=None, error_message=_error(exc, provider))
        except (RuntimeError, ValueError, KeyError) as exc:
            if not self._cancelled(job_id):
                self.store.update_job(job_id, status="failed", progress=None, error_message=str(exc) or "The provider's answer could not be read.")
        finally:
            with self.lock:
                self.active.pop(job_id, None)

    def _post(self, url, body, headers, content_type):
        request = urllib.request.Request(url, data=body, method="POST", headers={**headers, "Content-Type": content_type})
        with self.opener(request, timeout=TIMEOUT) as response:
            return response.read(), response.headers.get("Content-Type", "")

    def _transcribe(self, runtime, api, headers, inputs, folder, job_id):
        recording = inputs["recording"][0]
        fields = {"model": runtime.model, "response_format": "verbose_json", "temperature": "0"}
        if inputs.get("language") not in (None, "", "auto"):
            fields["language"] = WHISPER_CODES.get(inputs["language"], "")
        terms = ", ".join(term.strip() for term in (inputs.get("terms") or "").replace("\n", ",").split(",") if term.strip())
        if terms:
            fields["prompt"] = terms
        boundary = uuid.uuid4().hex
        body = io.BytesIO()
        for name, value in fields.items():
            if value:
                body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
        filename = re.sub(r'["\r\n]', "_", recording.get("original") or recording["name"])
        body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
                   f"Content-Type: {recording.get('mime') or 'application/octet-stream'}\r\n\r\n".encode())
        body.write(Path(recording["path"]).read_bytes())
        body.write(f"\r\n--{boundary}--\r\n".encode())
        self.store.update_job(job_id, status="running", progress=f"Listening on {runtime.provider_name}")
        raw, _ = self._post(api + "/audio/transcriptions", body.getvalue(), headers, f"multipart/form-data; boundary={boundary}")
        answer = json.loads(raw.decode("utf-8", errors="replace"))
        segments = [{"start": float(item["start"]), "end": float(item["end"]), "text": str(item.get("text", "")).strip()}
                    for item in answer.get("segments") or [] if isinstance(item, dict) and str(item.get("text", "")).strip()]
        if not segments and str(answer.get("text", "")).strip():
            segments = [{"text": str(answer["text"]).strip()}]
        if not segments:
            raise ValueError("No speech was found in that recording.")
        files = _transcript_files().render(segments)
        outputs = []
        for name, text in files.items():
            (folder / name).write_text(text, encoding="utf-8")
            outputs.append({"name": name, "mime": MIMES[name], "bytes": (folder / name).stat().st_size})
        text = " ".join(segment["text"] for segment in segments)
        seconds = float(answer.get("duration") or 0)
        record = {"engine": runtime.model, "language": answer.get("language") or inputs.get("language") or "auto", "audio_seconds": round(seconds, 1),
                  "terms": [term for term in terms.split(", ") if term], "text": text, "segments": segments}
        (folder / "transcript.json").write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding="utf-8")
        outputs.append({"name": "transcript.json", "mime": "application/json", "bytes": (folder / "transcript.json").stat().st_size})
        details = {"engine": runtime.model, "audio_seconds": round(seconds, 1), "words": len(text.split()), "language": record["language"],
                   "times": "yes" if "transcript.srt" in files else "no"}
        return outputs, details, f"{len(text.split())} words from {seconds / 60:.1f} minutes of audio"

    def _speak(self, runtime, api, headers, inputs, folder, job_id):
        pieces = parts(inputs["text"])
        takes = []
        for number, piece in enumerate(pieces, 1):
            if self._cancelled(job_id):
                raise RuntimeError("Cancelled.")
            self.store.update_job(job_id, status="running", progress=f"Speaking on {runtime.provider_name}" + (f" (part {number} of {len(pieces)})" if len(pieces) > 1 else ""))
            body = json.dumps({"model": runtime.model, "input": piece, "voice": inputs["voice"], "response_format": "wav"}).encode()
            raw, kind = self._post(api + "/audio/speech", body, headers, "application/json")
            if "json" in kind:
                raise ValueError(f"{runtime.provider_name} sent no audio.")
            takes.append(raw)
        try:
            audio, seconds = join_wavs(takes)
        except (wave.Error, EOFError) as exc:
            raise ValueError(f"{runtime.provider_name} sent audio that could not be read.") from exc
        name = f"speech-{job_id[:8]}.wav"
        (folder / name).write_bytes(audio)
        return ([{"name": name, "mime": "audio/wav", "bytes": len(audio)}], {"voice": inputs["voice"], "audio_seconds": round(seconds, 1), "parts": len(pieces)},
                f"{seconds:.0f} s of speech")
