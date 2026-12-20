"""One transcription in WSL with CUDA, for the Windows transcription models (workers/transcribe_linux_worker.py starts it).

    python transcribe_step.py serve ENGINE MODEL     (load once; one JSON request a line on stdin, one reply a line)
    python transcribe_step.py ENGINE MODEL AUDIO.wav OUT.json LANGUAGE TERMS     (one transcription, for checks)

ENGINE is qwen3_asr (the qwen-asr package; parts of up to 30 s cut at pauses, each with its time), whisper (transformers'
speech recognition pipeline with times; TERMS go in as its prompt) or parakeet (NeMo, its own times; it takes no language or
terms). AUDIO is 16 kHz mono. LANGUAGE is a name the form offers or "auto". OUT gets [{start, end, text}]; the last line printed
is {"ok": true, ...} or {"ok": false, "error": ...}, as for workers/meeting_pipeline.py.
"""
import json
import sys
import time

import numpy as np

SAMPLE_RATE = 16000
PART_SECONDS = 30.0
WHISPER_CODES = {"English": "en", "Spanish": "es", "French": "fr", "German": "de", "Italian": "it", "Portuguese": "pt", "Dutch": "nl", "Polish": "pl",
                 "Russian": "ru", "Japanese": "ja", "Korean": "ko", "Chinese": "zh", "Arabic": "ar", "Hindi": "hi", "Turkish": "tr",
                 "Vietnamese": "vi", "Swedish": "sv", "Czech": "cs", "Greek": "el"}


def load_audio(path):
    import soundfile
    audio, rate = soundfile.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
    return audio


def parts(audio, longest=PART_SECONDS, shortest=20.0, frame=0.05):
    """(start, end) in seconds: pieces of at most `longest` seconds, each cut at the quietest moment after `shortest` seconds."""
    total = len(audio) / SAMPLE_RATE
    hop = int(frame * SAMPLE_RATE)
    energy = np.sqrt(np.convolve(audio ** 2, np.ones(hop) / hop, mode="same")) if len(audio) > hop else audio
    out, start = [], 0.0
    while total - start > longest:
        lo, hi = int((start + shortest) * SAMPLE_RATE), int((start + longest) * SAMPLE_RATE)
        cut = (lo + int(np.argmin(energy[lo:hi]))) / SAMPLE_RATE
        out.append((start, cut))
        start = cut
    out.append((start, total))
    return [(a, b) for a, b in out if b - a >= 0.1]


def load_qwen3_asr(model):
    import torch
    from qwen_asr import Qwen3ASRModel
    return Qwen3ASRModel.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda:0", max_inference_batch_size=16, max_new_tokens=1024)


def qwen3_asr(asr, audio, language, terms):
    spans = parts(audio)
    clips = [(audio[int(a * SAMPLE_RATE):int(b * SAMPLE_RATE)], SAMPLE_RATE) for a, b in spans]
    kwargs = {"context": [terms] * len(clips)} if terms else {}
    lang = None if language in (None, "", "auto") else language
    results = asr.transcribe(audio=clips, language=[lang] * len(clips), **kwargs)
    found = results[0].language if results and getattr(results[0], "language", None) else lang
    return [{"start": round(a, 2), "end": round(b, 2), "text": r.text.strip()} for (a, b), r in zip(spans, results) if r.text.strip()], found


def load_whisper(model):
    import torch
    from transformers import pipeline
    return pipeline("automatic-speech-recognition", model=model, torch_dtype=torch.float16, device="cuda:0")


def whisper(asr, audio, language, terms):
    import torch
    generate = {"task": "transcribe"}
    if language not in (None, "", "auto"):
        generate["language"] = WHISPER_CODES.get(language, language)
    if terms:
        generate["prompt_ids"] = torch.tensor(asr.tokenizer.get_prompt_ids(terms)).to("cuda:0")
    out = asr({"raw": audio, "sampling_rate": SAMPLE_RATE}, chunk_length_s=30, batch_size=8, return_timestamps=True, generate_kwargs=generate)
    segments = []
    for chunk in out.get("chunks") or []:
        start, end = chunk.get("timestamp") or (None, None)
        text = (chunk.get("text") or "").strip()
        if terms and text.startswith(terms):  # the prompt can come back at the start of the text
            text = text[len(terms):].strip()
        if text:
            segments.append({"start": round(float(start or 0), 2), "end": round(float(end if end is not None else start or 0), 2), "text": text})
    if not segments and (out.get("text") or "").strip():
        segments = [{"text": out["text"].strip()}]
    return segments, language if language not in (None, "", "auto") else None


def load_parakeet(model):
    import nemo.collections.asr as nemo_asr
    asr = nemo_asr.models.ASRModel.restore_from(model) if model.endswith(".nemo") else nemo_asr.models.ASRModel.from_pretrained(model)
    return asr.cuda().eval()


def parakeet(asr, audio, language, terms, window=600.0):
    """Parakeet reads up to about 24 minutes at once; longer recordings go in ten-minute windows."""
    segments = []
    total = len(audio) / SAMPLE_RATE
    starts = [0.0] if total <= 1200 else [a for a, _ in parts(audio, longest=window, shortest=window - 60)]
    bounds = starts + [total]
    for i, start in enumerate(starts):
        clip = audio[int(start * SAMPLE_RATE):int(bounds[i + 1] * SAMPLE_RATE)]
        out = asr.transcribe([clip], timestamps=True, batch_size=1, verbose=False)[0]
        stamps = (getattr(out, "timestamp", None) or {}).get("segment") or []
        if stamps:
            segments += [{"start": round(start + float(s["start"]), 2), "end": round(start + float(s["end"]), 2), "text": s["segment"].strip()}
                         for s in stamps if s.get("segment", "").strip()]
        elif (out.text or "").strip():
            segments.append({"start": round(start, 2), "end": round(bounds[i + 1], 2), "text": out.text.strip()})
    return segments, None


ENGINES = {"qwen3_asr": (load_qwen3_asr, qwen3_asr), "whisper": (load_whisper, whisper), "parakeet": (load_parakeet, parakeet)}


def run(engine, asr, request):
    """One request {audio, out, language, terms}: the segments written to `out`, and the reply."""
    started = time.time()
    segments, found = ENGINES[engine][1](asr, load_audio(request["audio"]), request.get("language") or "auto", (request.get("terms") or "").strip())
    with open(request["out"], "w", encoding="utf-8") as out:
        json.dump(segments, out, ensure_ascii=False)
    return {"ok": True, "seconds": round(time.time() - started, 1), "segments": len(segments), "language": found}


def serve(engine, model):
    """Load the model once, say so, then answer one JSON request per line on stdin until it closes."""
    import torch
    started = time.time()
    asr = ENGINES[engine][0](model)
    print(json.dumps({"ready": True, "seconds": round(time.time() - started, 1)}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = {}
        try:
            request = json.loads(line)
            reply = run(engine, asr, request)
            reply["peak_gib"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
        except Exception as exc:  # noqa: BLE001 - reported to the worker as the request's error
            reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        reply["id"] = request.get("id") if isinstance(request, dict) else None
        print(json.dumps(reply), flush=True)
        torch.cuda.empty_cache()


def main():
    if sys.argv[1:2] == ["serve"]:
        engine, model = sys.argv[2], sys.argv[3]
        if engine not in ENGINES:
            print(json.dumps({"ready": False, "error": f"engine must be one of {', '.join(ENGINES)}"}), flush=True)
            sys.exit(1)
        serve(engine, model)
        return
    engine, model, audio_path, out_path, language, terms = (sys.argv[1:] + [""] * 6)[:6]
    try:
        if engine not in ENGINES:
            raise ValueError(f"engine must be one of {', '.join(ENGINES)}")
        print(json.dumps(run(engine, ENGINES[engine][0](model), {"audio": audio_path, "out": out_path, "language": language, "terms": terms})))
    except Exception as exc:  # noqa: BLE001 - reported to the worker as the step's error
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}))
        sys.exit(1)


if __name__ == "__main__":
    main()
