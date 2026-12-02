"""OPL2 register streams: render them to audio through Nuked OPL3, and read them back as notes.

A stream is a list of (tick, register, value). Rendering needs build/libnukedshim.so (see build.sh).
Notes are read the way the chip plays them: a channel's key-on bit (registers B0-B8) starts a note at the pitch its
frequency number and block give, and key-off (or a new pitch while held) ends it. A note's patch is the channel's
operator registers at key-on, so instrument changes on one channel are visible.
"""
import ctypes
import math
import wave
from pathlib import Path

OPL_CLOCK_RATE = 49716
MOD_OFFSET = [0, 1, 2, 8, 9, 10, 16, 17, 18]  # modulator operator of channels 0-8 (the carrier is 3 above)
RHYTHM = {4: ("BD", 36), 3: ("SD", 38), 2: ("TT", 45), 1: ("CY", 49), 0: ("HH", 42)}  # register BD bit -> drum
HERE = Path(__file__).resolve().parent


def render(writes, tick_hz, seconds=None, rate=44100):
    """Interleaved stereo 16-bit PCM of the stream played at tick_hz ticks per second."""
    lib = ctypes.CDLL(str(HERE / "build" / "libnukedshim.so"))
    lib.opl_new.restype = ctypes.c_void_p
    lib.opl_new.argtypes = [ctypes.c_uint]
    lib.opl_write.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_ubyte]
    lib.opl_render.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_short), ctypes.c_uint]
    lib.opl_free.argtypes = [ctypes.c_void_p]
    chip = lib.opl_new(rate)
    total = int(seconds * tick_hz) if seconds else (writes[-1][0] + 1 if writes else 0)
    pcm, i, frames = bytearray(), 0, 0.0
    one = (ctypes.c_short * 2)()
    for tick in range(total):
        while i < len(writes) and writes[i][0] <= tick:
            lib.opl_write(chip, writes[i][1], writes[i][2])
            i += 1
            # A real driver waits about 25 us after each write (the AdLib's required delay), so the chip runs a sample
            # between writes. Without it a key-off followed by a key-on is never seen and the note does not restart.
            lib.opl_render(chip, one, 1)
            pcm += bytes(one)
        frames += rate / tick_hz
        n = int(frames) - len(pcm) // 4
        if n > 0:
            buf = (ctypes.c_short * (2 * n))()
            lib.opl_render(chip, buf, n)
            pcm += bytes(buf)
    lib.opl_free(chip)
    return bytes(pcm)


def save_wav(pcm, path, rate=44100):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm)


def midi_pitch(fnum, block):
    if not fnum:
        return None
    return round(69 + 12 * math.log2(fnum * OPL_CLOCK_RATE / (1 << (20 - block)) / 440))


def notes(writes):
    """(notes [(start, end, channel, pitch, patch)], rhythm hits [(tick, name)], patches {id: register dict})."""
    regs, playing, found, hits, patches = {}, {}, [], [], {}
    rhythm_before = 0

    def patch_of(ch):
        mod, car = MOD_OFFSET[ch], MOD_OFFSET[ch] + 3
        record = {f"{base:02X}+{op:02X}": regs.get(base + op, 0) for base in (0x20, 0x40, 0x60, 0x80, 0xE0) for op in (mod, car)}
        record["C0"] = regs.get(0xC0 + ch, 0)
        key = tuple(v & 0xC0 if k.startswith("40+") and i % 2 == 1 else v  # the carrier level is the note's volume
                    for i, (k, v) in enumerate(record.items()))
        if key not in patches:
            patches[key] = (len(patches), record)
        return patches[key][0]

    for tick, reg, value in writes:
        before = regs.get(reg, 0)
        regs[reg] = value
        if 0xB0 <= reg <= 0xB8:
            ch = reg - 0xB0
            pitch = midi_pitch(regs.get(0xA0 + ch, 0) | ((value & 3) << 8), (value >> 2) & 7)
            held, on = bool(before & 0x20), bool(value & 0x20)
            if held and ch in playing and (not on or playing[ch][1] != pitch):
                start, p, patch = playing.pop(ch)
                found.append((start, tick, ch, p, patch))
            if on and ch not in playing and pitch is not None:
                playing[ch] = (tick, pitch, patch_of(ch))
        elif reg == 0xBD:
            if value & 0x20:
                for bit, (name, _) in RHYTHM.items():
                    if value & ~rhythm_before & (1 << bit):
                        hits.append((tick, name))
            rhythm_before = value
    end = writes[-1][0] if writes else 0
    found += [(start, end, ch, p, patch) for ch, (start, p, patch) in playing.items()]
    return sorted(found), hits, {pid: record for pid, record in patches.values()}


def write_midi(found, hits, path, ticks_per_beat_of_stream, tempo_us):
    """One MIDI track per chip channel (rhythm-mode hits on channel 10); a text event marks each patch change."""
    import mido

    scale = 8  # MIDI ticks per stream tick
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat_of_stream * scale)
    tracks = {}
    for start, end, ch, pitch, patch in found:
        tracks.setdefault(ch, []).append((start, end, pitch, patch))
    if hits:
        tracks["rhythm"] = [(t, t + 1, next(n for b, (d, n) in RHYTHM.items() if d == name), None) for t, name in hits]
    for key in sorted(tracks, key=str):
        track = mido.MidiTrack()
        mid.tracks.append(track)
        track.append(mido.MetaMessage("track_name", name=f"OPL channel {key}" if key != "rhythm" else "OPL rhythm mode"))
        if len(mid.tracks) == 1:
            track.append(mido.MetaMessage("set_tempo", tempo=tempo_us))
        midi_ch = 9 if key == "rhythm" else key
        events, last_patch = [], None
        for start, end, pitch, patch in tracks[key]:
            if patch is not None and patch != last_patch:
                events.append((start * scale, 0, mido.MetaMessage("text", text=f"patch {patch}")))
                last_patch = patch
            events.append((start * scale, 2, mido.Message("note_on", channel=midi_ch, note=pitch, velocity=100)))
            events.append((max(end, start + 1) * scale, 1, mido.Message("note_off", channel=midi_ch, note=pitch, velocity=0)))
        now = 0
        for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
            track.append(msg.copy(time=t - now))
            now = t
    mid.save(path)
