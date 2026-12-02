"""A YuE2 melody.abc -> arranged MIDI (lead, oom-pah bass, off-beat chords, drums) -> AdLib (OPL2) WAV.

    python adlib_render.py melody.abc out_dir [--bank 0] [--emulator 6] [--lead 80]
"""
import argparse
import ctypes
import subprocess
import wave
from collections import defaultdict
from pathlib import Path

import mido

HERE = Path(__file__).resolve().parent
ABC2MIDI = HERE / "build" / "abc2midi"
LIB = HERE / "build" / "libADLMIDI.so"

# Diatonic triads of a major key, by scale degree (I, ii, iii, IV, V, vi), as semitone offsets from the tonic.
TRIADS = {"I": (0, 4, 7), "ii": (2, 5, 9), "iii": (4, 7, 11), "IV": (5, 9, 0), "V": (7, 11, 2), "vi": (9, 0, 4)}
PREFERENCE = {"I": 1.15, "IV": 1.1, "V": 1.1, "vi": 1.0, "ii": 0.9, "iii": 0.8}  # the march-friendly chords win ties
KEYS = {"C": 0, "G": 7, "D": 2, "A": 9, "E": 4, "B": 11, "F": 5, "Bb": 10, "Eb": 3, "Ab": 8}


def melody_notes(abc_path, work):
    """(notes [(start, end, pitch)], ticks per beat, tempo, tonic pitch class) from the score, via abc2midi."""
    mid_path = work / "melody.mid"
    subprocess.run([str(ABC2MIDI), str(abc_path), "-o", str(mid_path)], check=True, capture_output=True)
    mid = mido.MidiFile(mid_path)
    tempo, notes = 500000, []
    for track in mid.tracks:
        now, on = 0, {}
        for msg in track:
            now += msg.time
            if msg.type == "set_tempo":
                tempo = msg.tempo
            elif msg.type == "note_on" and msg.velocity:
                on[msg.note] = now
            elif msg.type in ("note_off", "note_on") and msg.note in on:
                notes.append((on.pop(msg.note), now, msg.note))
    key = next((line[2:].strip() for line in abc_path.read_text().splitlines() if line.startswith("K:")), "C")
    return sorted(notes), mid.ticks_per_beat, tempo, KEYS.get(key.split()[0].rstrip("m"), 0)


def choose_chords(notes, tpb, tonic, span_beats=2):
    """One diatonic chord per half bar: the triad whose tones the melody sounds longest in that span."""
    span = tpb * span_beats
    weight = defaultdict(lambda: defaultdict(float))
    for start, end, pitch in notes:
        t = start
        while t < end:
            slot = t // span
            stop = min(end, (slot + 1) * span)
            first = 1.5 if t == slot * span else 1.0  # a note on the downbeat counts more
            weight[slot][(pitch - tonic) % 12] += (stop - t) * first
            t = stop
    last = max(end for _, end, _ in notes) // span + 1
    chords, previous = [], "I"
    for slot in range(last):
        w = weight.get(slot)
        if not w:
            chords.append(previous)
            continue
        score = {name: PREFERENCE[name] * sum(w.get(pc, 0) for pc in tones) - 0.3 * sum(v for pc, v in w.items() if pc not in tones)
                 for name, tones in TRIADS.items()}
        previous = max(score, key=score.get)
        chords.append(previous)
    return chords, span, last


def arrange(notes, tpb, tempo, tonic, lead_program, out_path):
    chords, span, _slots = choose_chords(notes, tpb, tonic)
    mid = mido.MidiFile(ticks_per_beat=tpb)
    events = defaultdict(list)  # channel -> [(time, msg)]

    def note(ch, t, length, pitch, vel):
        events[ch].append((t, mido.Message("note_on", channel=ch, note=pitch, velocity=vel)))
        events[ch].append((t + length, mido.Message("note_off", channel=ch, note=pitch, velocity=0)))

    for start, end, pitch in notes:  # the lead, an octave up if the tune sits low
        note(0, start, max(1, end - start - tpb // 16), pitch + (12 if pitch < 60 else 0), 110)
    half, eighth = tpb, tpb // 2
    for slot, name in enumerate(chords):
        root = tonic + TRIADS[name][0]
        base = slot * span
        bass_root = 36 + (root % 12)
        note(1, base, eighth, bass_root, 105)                      # oom (root on the beat)
        note(1, base + half, eighth, bass_root + 7 if bass_root + 7 < 55 else bass_root - 5, 95)  # oom (fifth)
        triad = sorted(60 + ((tonic + pc) % 12) for pc in TRIADS[name])
        for beat in (0, 1):                                         # pah (off-beat stabs)
            for p in triad:
                note(2, base + beat * half + eighth, eighth // 2, p, 70)
        for beat in (0, 1):                                         # drums: kick 1 and 3, snare 2 and 4, hats on eighths
            t = base + beat * half
            note(9, t, eighth // 2, 36 if (slot * 2 + beat) % 2 == 0 else 38, 100)
            note(9, t, eighth // 4, 42, 60)
            note(9, t + eighth, eighth // 4, 42, 50)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=tempo))
    for ch, program in ((0, lead_program), (1, 38), (2, 4)):        # lead, synth bass 1, electric piano 1
        track.append(mido.Message("program_change", channel=ch, program=program))
    merged = sorted(((t, msg) for evs in events.values() for t, msg in evs),
                    key=lambda e: (e[0], e[1].type == "note_on"))  # note-offs before note-ons at the same tick
    now = 0
    for t, msg in merged:
        track.append(msg.copy(time=t - now))
        now = t
    mid.save(out_path)
    return chords


def render(midi_path, wav_path, bank, emulator, rate=44100):
    lib = ctypes.CDLL(str(LIB))
    lib.adl_init.restype = ctypes.c_void_p
    lib.adl_errorInfo.restype = ctypes.c_char_p
    for fn in ("adl_setNumChips", "adl_setBank", "adl_switchEmulator", "adl_openFile", "adl_play", "adl_setLoopEnabled", "adl_close"):
        getattr(lib, fn).argtypes = [ctypes.c_void_p] + ([ctypes.c_char_p] if fn == "adl_openFile" else
                                                          [ctypes.c_int, ctypes.POINTER(ctypes.c_short)] if fn == "adl_play" else
                                                          [] if fn == "adl_close" else [ctypes.c_int])
    dev = lib.adl_init(rate)
    lib.adl_switchEmulator(dev, emulator)
    lib.adl_setNumChips(dev, 1)
    if lib.adl_setBank(dev, bank) < 0 or lib.adl_openFile(dev, str(midi_path).encode()) < 0:
        raise RuntimeError(lib.adl_errorInfo(dev).decode())
    lib.adl_setLoopEnabled(dev, 0)
    chunk = (ctypes.c_short * 8192)()
    frames = bytearray()
    while (got := lib.adl_play(dev, 8192, chunk)) > 0:
        frames += bytes(memoryview(chunk).cast("B")[: got * 2])
    lib.adl_close(dev)
    with wave.open(str(wav_path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(bytes(frames))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("abc", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--bank", type=int, default=0)
    cli.add_argument("--emulator", type=int, default=6)  # ADLMIDI_EMU_MAME_OPL2
    cli.add_argument("--lead", type=int, default=80)     # GM square lead
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    notes, tpb, tempo, tonic = melody_notes(args.abc, args.out)
    chords = arrange(notes, tpb, tempo, tonic, args.lead, args.out / "arranged.mid")
    wav = args.out / f"adlib-bank{args.bank}-lead{args.lead}.wav"
    render(args.out / "arranged.mid", wav, args.bank, args.emulator)
    print(f"{len(notes)} melody notes, {60_000_000 / tempo:.0f} BPM, chords: {' '.join(chords[:16])} ...")
    print(wav)


if __name__ == "__main__":
    main()
