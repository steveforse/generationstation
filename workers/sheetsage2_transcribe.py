"""Reads the melody of a recording as ABC notation with SheetSage2, for a new version of a song (a YuE2 cover).

Runs in its own environment (SheetSage2 pins its own torch and transformers; see docs/development.md), started once per song by
workers/yue2_worker.py and gone when it finishes, so its memory is free again before YuE2 sings.

    python sheetsage2_transcribe.py MODEL_DIR AUDIO OUTPUT_ABC [--full]

MODEL_DIR is the SheetSage2 download (its MERT2 backbone is read from the MERT-v2-FullSong folder beside it). The audio is read
with soundfile (wav, mp3, flac, ogg), so FFmpeg is not needed. Without --full the score is melody only, as the model card
recommends for covers; --full keeps the chord symbols. One JSON line on stdout: {"seconds": ...} or {"error": ...}.
"""
import json
import os
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def transcribe(model_dir, audio_path, output, full=False):
    import soundfile as sf
    import torch
    from transformers import AutoModel

    started = time.perf_counter()
    waveform, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    # The MERT2 backbone SheetSage2 adapts; it checks the files' hashes against the revision it was trained on.
    backbone = os.path.join(os.path.dirname(os.path.normpath(model_dir)), "MERT-v2-FullSong")
    model = AutoModel.from_pretrained(model_dir, base_model_path=backbone, trust_remote_code=True, local_files_only=True,
                                      device_map="cuda").eval()
    with torch.inference_mode():
        result = model.transcribe(waveform.T, sampling_rate=rate, melody_only=not full)
    abc = result["abc"]
    if not isinstance(abc, str) or not abc.strip():
        raise RuntimeError("No melody could be read from that song.")
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(abc)
    return {"seconds": round(time.perf_counter() - started, 1), "audio_seconds": round(len(waveform) / rate, 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    try:
        print(json.dumps(transcribe(*args[:3], full="--full" in argv)), flush=True)
    except Exception as error:  # noqa: BLE001 - reported to the worker as one line
        print(json.dumps({"error": f"{type(error).__name__}: {error}"}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
