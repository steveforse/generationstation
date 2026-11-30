"""Transcription and speech on a hosted provider: which listed models go where, a job from the form to its files, and what the chat
offers (no network: the provider is a stand-in that answers like Groq)."""
import io
import json
import time
import urllib.error
import wave

import pytest

from generationstation import hosted_media
from generationstation.chat import ChatManager
from generationstation.generation import GenerationManager
from generationstation.hosted_media import HostedMedia, join_wavs, parts
from generationstation.lifecycle import LifecycleError
from generationstation.providers import ProviderConfig, ProviderRegistry, output_of
from generationstation.runtimes import Catalog
from generationstation.uploads import UploadStore

LISTED = {"data": [
    {"id": "openai/gpt-oss-120b", "output_modalities": ["text"]},
    {"id": "whisper-large-v3", "input_modalities": ["audio"], "output_modalities": ["transcription"]},
    {"id": "canopylabs/orpheus-v1-english", "output_modalities": ["speech"]},
]}


def tone(seconds=0.5, rate=8000):
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\x00\x01" * int(seconds * rate))
    return out.getvalue()


class Provider:
    """Answers /models, /audio/transcriptions (verbose_json) and /audio/speech (a WAV), keeping each audio request."""
    def __init__(self, speech_error=None, down=False):
        self.requests, self.speech_error, self.down = [], speech_error, down

    def __call__(self, request, timeout=None):
        url = request.full_url
        if self.down:
            raise urllib.error.URLError("down")
        if url.endswith("/models"):
            return io.BytesIO(json.dumps(LISTED).encode())
        self.requests.append((url, dict(request.header_items()), request.data))
        if url.endswith("/audio/transcriptions"):
            answer = {"language": "English", "duration": 4.2, "text": "Hello there. General Kenobi.",
                      "segments": [{"start": 0, "end": 1.5, "text": " Hello there."}, {"start": 1.8, "end": 4.2, "text": " General Kenobi."}]}
            return Reply(json.dumps(answer).encode(), "application/json")
        if self.speech_error:
            raise urllib.error.HTTPError(url, 400, "no", {}, io.BytesIO(json.dumps({"error": {"message": self.speech_error}}).encode()))
        return Reply(tone(), "audio/wav")


class Reply(io.BytesIO):
    def __init__(self, data, kind):
        super().__init__(data)
        self.headers = {"Content-Type": kind}


class JobStore:
    def __init__(self):
        self.jobs = {}

    def runtime_states(self):
        return {}

    def create_job(self, *, job_id, model_id, load_operation_id, inputs, launch=None):
        self.jobs[job_id] = {"id": job_id, "model_id": model_id, "inputs": inputs, "status": "queued", "progress": None, "outputs": [],
                             "error_message": None, "created_at": None, "finished_at": None, "details": None, "launch": launch}
        return dict(self.jobs[job_id])

    def update_job(self, job_id, *, status, progress=None, outputs=None, error_message=None, details=None):
        job = self.jobs[job_id]
        job.update(status=status, progress=progress)
        if outputs is not None:
            job["outputs"] = outputs
        if error_message is not None:
            job["error_message"] = error_message
        if details is not None:
            job["details"] = details
        return dict(job)

    def get_job(self, job_id):
        return dict(self.jobs[job_id]) if job_id in self.jobs else None

    def delete_job(self, job_id):
        self.jobs.pop(job_id, None)


def setup(tmp_path, provider=None, ticked=("whisper-large-v3", "canopylabs/orpheus-v1-english", "openai/gpt-oss-120b")):
    provider = provider or Provider()
    registry = ProviderRegistry({"groq": ProviderConfig(name="Groq", base_url="https://api.groq.com/openai", api_key_env="GROQ_API_KEY")},
                                tmp_path / "providers.json", opener=provider, environ={"GROQ_API_KEY": "secret"})
    registry.set_enabled("groq", list(ticked))
    store = JobStore()
    media = HostedMedia(registry, store, tmp_path / "hosted", opener=provider)
    uploads = UploadStore(tmp_path)
    generation = GenerationManager(store, Catalog(), uploads, hosted=media)
    return registry, media, generation, uploads, provider


def finish(generation, job_id, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = generation.get(job_id)
        if job["status"] in ("done", "failed", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError("the job did not finish")


def test_each_listed_model_is_sorted_by_what_it_gives_back():
    assert output_of({"id": "whisper-large-v3", "output_modalities": ["transcription"]}) == "transcription"
    assert output_of({"id": "canopylabs/orpheus-v1-english", "output_modalities": ["speech"]}) == "speech"
    assert output_of({"id": "some/image-model", "architecture": {"output_modalities": ["image"]}}) is None
    assert output_of({"id": "google/lyria-3-pro-preview", "architecture": {"output_modalities": ["text", "audio"]}}) == "text"
    assert output_of({"id": "text-embedding-3", "mode": "embedding"}) is None
    assert output_of({"id": "whisper", "mode": "audio_transcription"}) == "transcription"
    assert output_of({"id": "whisper-1"}) == "transcription" and output_of({"id": "tts-1-hd"}) == "speech" and output_of({"id": "dall-e-3"}) is None
    assert output_of({"id": "gpt-5"}) == "text"


def test_the_chat_gets_the_chat_models_and_the_pages_the_others(tmp_path):
    registry, media, _, _, _ = setup(tmp_path)
    assert registry.hosted_ids() == ["groq:openai/gpt-oss-120b"]
    assert registry.target("groq:whisper-large-v3") is None
    assert sorted(media.runtimes()) == ["groq:canopylabs/orpheus-v1-english", "groq:whisper-large-v3"]
    described = media.describe(media.runtimes()["groq:whisper-large-v3"])
    assert described["kind"] == "hosted" and described["workload"] == "transcription"
    assert described["generation"]["transcribe"]["speakers"] == "none" and described["generation"]["transcribe"]["times"] == "lines"
    speech = media.describe(media.runtimes()["groq:canopylabs/orpheus-v1-english"])["generation"]
    assert (speech["make_label"], speech["result_noun"]) == ("Make speech", "recording")
    voice = next(item for item in speech["modes"][0]["inputs"] if item["key"] == "voice")
    assert list(voice["options"][:2]) == ["autumn", "diana"] and speech["speech"]["direction"]["cues"]["open"] == "["


def test_a_recording_is_sent_to_the_provider_and_comes_back_as_transcript_files(tmp_path):
    _, _, generation, uploads, provider = setup(tmp_path)
    upload = uploads.save("meeting.wav", [tone()])
    job = generation.create("groq:whisper-large-v3", {"recording": [upload["id"]], "language": "English", "terms": "Kenobi, Grievous"})
    job = finish(generation, job["id"])
    assert job["status"] == "done", job["error_message"]
    assert {o["name"] for o in job["outputs"]} == {"transcript.md", "transcript.txt", "transcript.srt", "transcript.vtt", "transcript.json"}
    url, headers, body = provider.requests[0]
    assert url == "https://api.groq.com/openai/v1/audio/transcriptions"
    assert headers["Authorization"] == "Bearer secret" and headers["User-agent"] == "GenerationStation/1.0"
    assert b'name="model"\r\n\r\nwhisper-large-v3' in body and b'name="language"\r\n\r\nen' in body and b'name="prompt"\r\n\r\nKenobi, Grievous' in body
    path, mime = generation.output_path(job["id"], "transcript.srt")
    assert mime == "application/x-subrip" and "General Kenobi." in path.read_text(encoding="utf-8")
    assert job["details"]["provider"] == "Groq" and job["details"]["words"] == 4


def test_long_text_is_spoken_in_parts_the_provider_takes_and_joined(tmp_path):
    _, _, generation, _, provider = setup(tmp_path)
    text = " ".join(f"This is sentence number {n} of a long reading." for n in range(12))
    job = finish(generation, generation.create("groq:canopylabs/orpheus-v1-english", {"mode": "builtin", "text": text, "voice": "troy"})["id"])
    assert job["status"] == "done", job["error_message"]
    sent = [json.loads(body) for _, _, body in provider.requests]
    assert len(sent) > 1 and all(len(item["input"]) <= 200 for item in sent) and {item["voice"] for item in sent} == {"troy"}
    assert " ".join(item["input"] for item in sent) == text
    assert job["details"]["audio_seconds"] == pytest.approx(0.5 * len(sent))
    path, _ = generation.output_path(job["id"], job["outputs"][0]["name"])
    with wave.open(str(path)) as reader:
        assert reader.getnframes() == 4000 * len(sent)


def test_parts_cut_at_sentence_ends_and_join_keeps_every_take():
    assert parts("One. Two. Three.", limit=9) == ["One. Two.", "Three."]
    assert all(len(piece) <= 10 for piece in parts("a" * 25 + " word", limit=10))
    audio, seconds = join_wavs([tone(0.25), tone(0.25)])
    assert seconds == pytest.approx(0.5) and wave.open(io.BytesIO(audio)).getnframes() == 4000


def test_the_providers_own_reason_for_refusing_is_shown(tmp_path):
    message = "The model `canopylabs/orpheus-v1-english` requires terms acceptance."
    _, _, generation, _, _ = setup(tmp_path, Provider(speech_error=message))
    job = finish(generation, generation.create("groq:canopylabs/orpheus-v1-english", {"mode": "builtin", "text": "Hi.", "voice": "troy"})["id"])
    assert job["status"] == "failed" and job["error_message"] == f"Groq answered 400. {message}"


def test_a_recording_over_the_providers_limit_is_refused_before_it_is_sent(tmp_path, monkeypatch):
    monkeypatch.setattr(hosted_media, "MAX_UPLOAD", 100)
    _, _, generation, uploads, provider = setup(tmp_path)
    upload = uploads.save("long.wav", [tone()])
    with pytest.raises(LifecycleError, match="at most 25 MB"):
        generation.create("groq:whisper-large-v3", {"recording": [upload["id"]]})
    assert provider.requests == [] and generation.store.jobs == {}


def test_a_provider_that_cannot_be_reached_offers_nothing(tmp_path):
    provider = Provider()
    registry, media, generation, _, _ = setup(tmp_path, provider)
    assert media.runtimes()
    provider.down = True
    registry.forget()
    assert media.runtimes() == {}
    with pytest.raises(LifecycleError, match="cannot be reached"):
        generation.create("groq:canopylabs/orpheus-v1-english", {"mode": "builtin", "text": "Hi.", "voice": "troy"})


def test_an_unticked_model_is_not_offered(tmp_path):
    _, media, generation, _, _ = setup(tmp_path, ticked=("whisper-large-v3",))
    assert list(media.runtimes()) == ["groq:whisper-large-v3"]
    with pytest.raises(LifecycleError, match="No configured model"):
        generation.create("groq:canopylabs/orpheus-v1-english", {"mode": "builtin", "text": "Hi.", "voice": "troy"})


def test_a_job_left_running_by_a_restart_is_reported_failed(tmp_path):
    _, _, generation, _, _ = setup(tmp_path)
    generation.store.create_job(job_id="j1", model_id="groq:whisper-large-v3", load_operation_id=None, inputs={})
    generation.store.update_job("j1", status="running", progress="Listening")
    job = generation.get("j1")
    assert job["status"] == "failed" and "restarted" in job["error_message"]


def test_the_chat_offers_them_through_the_shared_tools(tmp_path):
    _, media, generation, uploads, _ = setup(tmp_path)

    class States(JobStore):
        def latest_launches(self):
            return {}
    chat = ChatManager(States(), Catalog(), generation, uploads)
    tools, handlers = chat._tools()
    names = {tool["function"]["name"] for tool in tools}
    assert {"transcribe", "speak"} <= names
    assert [item[0] for item in handlers["transcribe"]["transcribe"]] == ["groq:whisper-large-v3"]
    speak = next(tool for tool in tools if tool["function"]["name"] == "speak")["function"]["description"]
    assert "orpheus-v1-english (Groq)" in speak
