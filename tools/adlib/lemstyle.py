"""Arrange a melody (a YuE2 melody.abc) in the style of the Lemmings AdLib tunes and render it through Nuked OPL3.

    python lemstyle.py melody.abc TUNES_DIR out.wav [--unit N] [--skip-bars 1] [--lead SPEC] [--levels]
    python lemstyle.py melody.abc TUNES_DIR audition.wav --audition SPEC SPEC ...   # 4 bars per lead, to compare

TUNES_DIR holds lemdrv.py's exports; the FM instruments are read from them (so no game data lives here). The habits
come from docs/lemmings-adlib-format.md ("Arranging habits"): four channels, every note held until the next, drums
played on the bass and counter channels between their notes, leads that change instrument by section.

    ch0  bass on the chord root with the kick in its gaps
    ch1  the melody, the loudest part; its instrument changes every section
    ch2  the chord arpeggiated below the melody, with hi-hat, snare and tom hits in its gaps
    ch3  a held chord tone, one per bar (Lemming1)

Each section (8 bars by default) takes one of four drum styles in turn, and its last bar a fill (snare roll or tom run,
alternating). Volume is set per part through the carrier level, as the game's driver sets each note's volume.
The tempo follows the score (16th = round(72.83 * 60 / (4 * Q)) ticks) unless --unit is given.
"""
import argparse
import json
import math
import re
from pathlib import Path

import arrange_abc
import oplchip

TICK_HZ = 1193182 / 16384
MOD_OFFSET = oplchip.MOD_OFFSET
# role: (tune export, patch id, fixed pitch for drums, attenuation in 0.75 dB steps). Instruments from the game's
# shared kit and its leads; the levels put the melody on top.
KIT = {
    "lead_a": ("06-Lemming1", 4, None, 0),
    "lead_b": ("12-Tim1", 1, None, 0),
    "counter": ("12-Tim1", 4, None, 12),
    "bass": ("06-Lemming1", 0, None, 10),
    "pad": ("06-Lemming1", 3, None, 16),
    "kick": ("12-Tim1", 3, 21, 12),
    "snare": ("06-Lemming1", 2, 71, 14),
    "tom": ("06-Lemming1", 1, 59, 12),
    "hat": ("09-Menace", 2, 99, 20),
}
# Sixteenth grids for one bar. ch0: x bass note, K kick. ch2: x arpeggio note, H hat, S snare, T tom.
STYLES = [
    {"name": "Lemming1 pulse", "ch0": "x.x.x.x.x.x.x.x.", "ch2": "T..T..x.x.x.S...", "pad": True},
    {"name": "Tim1 backbeat", "ch0": "x.x.K.x.x.x.K.x.", "ch2": "x.H.x.H.x.H.x.H.", "pad": True},
    {"name": "Menace interleave", "ch0": "x.x.x.x.x.x.x.x.", "ch2": "x.H.K.x.x.H.S.H.", "pad": False},
    {"name": "syncopated", "ch0": "x..xK.x..x.xK..x", "ch2": "x.Hx.S.xH.x.S.Hx", "pad": True},
]
FILLS = [
    {"ch0": "x.x.K.x.x.x.K.KK", "ch2": "x.H.S.x.SSSSSSSS"},  # snare roll
    {"ch0": "x.x.K.x.K...K.K.", "ch2": "x.H.S.x.T.T.TTTT"},  # tom run
]


def patch_record(tunes_dir, spec):
    """An instrument by spec: "TUNE:PATCH" from a Lemmings export (e.g. 06-Lemming1:4), or "gm:BANK:PROGRAM" from a
    libADLMIDI bank (e.g. gm:0:110, the Fat Man Fiddle)."""
    if spec.startswith("gm:"):
        import fmbank

        _, bank, program = spec.split(":")
        return fmbank.instrument(int(bank), int(program))
    stem, pid = spec.split(":")
    return dict(json.loads((Path(tunes_dir) / f"{stem}.json").read_text())["patches"][pid])


def load_kit(tunes_dir, lead=None):
    kit = {}
    for role, (stem, pid, pitch, level) in KIT.items():
        spec = lead if lead and role.startswith("lead") else f"{stem}:{pid}"
        record = patch_record(tunes_dir, spec)
        mod_level, car_level = [k for k in record if k.startswith("40+")]
        record[car_level] = (record[car_level] & 0xC0) | min(63, level)  # keep the key scaling, set the volume
        if record["C0"] & 1:  # additive: the modulator is heard too, so it is turned down by the same amount
            record[mod_level] = (record[mod_level] & 0xC0) | min(63, (record[mod_level] & 0x3F) + level)
        kit[role] = (record, pitch)
    return kit


def fnum_block(pitch):
    freq = 440 * 2 ** ((pitch - 69) / 12)
    for block in range(8):
        fnum = round(freq * (1 << (20 - block)) / oplchip.OPL_CLOCK_RATE)
        if fnum < 1024:
            return fnum, block
    return 1023, 7


class Channel:
    """One OPL channel as the driver plays it: a new note keys the last off and the new one on, in the same tick."""

    def __init__(self, ch, writes):
        self.ch, self.writes, self.patch, self.last = ch, writes, None, None

    def note(self, tick, pitch, record):
        self.off(tick)
        if record is not self.patch:
            self.patch = record
            mod, car = MOD_OFFSET[self.ch], MOD_OFFSET[self.ch] + 3
            for base in (0x20, 0x40, 0x60, 0x80, 0xE0):
                values = [v for k, v in record.items() if k.startswith(f"{base:02X}+")]
                self.writes += [(tick, base + mod, values[0]), (tick, base + car, values[1])]
            self.writes.append((tick, 0xC0 + self.ch, record["C0"]))
        fnum, block = fnum_block(pitch)
        self.writes += [(tick, 0xA0 + self.ch, fnum & 0xFF), (tick, 0xB0 + self.ch, 0x20 | (block << 2) | (fnum >> 8))]
        self.last = (fnum, block)

    def off(self, tick):
        if self.last:
            fnum, block = self.last
            self.writes.append((tick, 0xB0 + self.ch, (block << 2) | (fnum >> 8)))
            self.last = None


def score_tempo(abc):
    match = re.search(r"^Q:\s*1/4\s*=\s*(\d+)", abc.read_text(), re.MULTILINE)
    return int(match.group(1)) if match else 120


def arrange(abc, tunes_dir, unit, bars_per_section, solo=None, lead=None, skip_bars=0, only_bars=None):
    """The chip writes of the arrangement. Bars follow the score's bar lines (4/4); the first skip_bars are left out
    and only_bars, when given, keeps that many after them."""
    kit = load_kit(tunes_dir, lead)
    melody, tpb, _tempo, tonic = arrange_abc.melody_notes(abc, abc.parent)
    sixteenth = tpb // 4
    chords, span, _ = arrange_abc.choose_chords(melody, tpb, tonic)  # one chord per half bar
    bar_ticks = 4 * tpb
    start = (min(s for s, _, _ in melody) // bar_ticks + skip_bars) * bar_ticks  # a bar line of the score
    step = lambda ticks: round((ticks - start) / sixteenth)
    bars = math.ceil((max(step(e) for _, e, _ in melody) + 1) / 16)
    if only_bars:
        bars = min(bars, only_bars)
    melody = [n for n in melody if 0 <= step(n[0]) < bars * 16]
    median = sorted(p for _, _, p in melody)[len(melody) // 2]
    lift = 12 * round((76 - median) / 12)  # the melody around MIDI 76, above the counter and the pad

    writes = [(0, 0x01, 0x20), (0, 0xBD, 0xC0), (0, 0x08, 0x00)]
    chans = [Channel(c, writes) for c in range(4)]
    events = []  # (sixteenth, channel, pitch, role)

    def triad_at(sx):
        index = (start + sx * sixteenth) // span  # chords are counted from the start of the score
        return arrange_abc.TRIADS[chords[min(max(index, 0), len(chords) - 1)]]

    for s, _e, p in melody:
        section = step(s) // 16 // bars_per_section
        events.append((step(s), 1, p + lift, "lead_a" if section % 2 == 0 else "lead_b"))
    for bar in range(bars):
        section, in_section = divmod(bar, bars_per_section)
        style = STYLES[section % len(STYLES)]
        grids = FILLS[section % len(FILLS)] if in_section == bars_per_section - 1 else style
        arp = 0
        for i in range(16):
            sx = bar * 16 + i
            triad = triad_at(sx)
            root = 24 + (tonic + triad[0]) % 12
            c0, c2 = grids["ch0"][i], grids["ch2"][i]
            if c0 == "x":  # root, with the fifth on the off-beat eighths for movement
                events.append((sx, 0, root + (7 if i % 8 == 6 else 0), "bass"))
            elif c0 == "K":
                events.append((sx, 0, kit["kick"][1], "kick"))
            if c2 == "x":  # the chord arpeggiated upward in MIDI 48-59: the counter's secondary rhythm
                tone = 48 + (tonic + triad[arp % 3]) % 12
                events.append((sx, 2, tone, "counter"))
                arp += 1
            elif c2 in "HSKT":
                role = {"H": "hat", "S": "snare", "K": "kick", "T": "tom"}[c2]
                events.append((sx, 2, kit[role][1], role))
        if style["pad"]:
            events.append((bar * 16, 3, 48 + (tonic + triad_at(bar * 16)[1]) % 12, "pad"))
        else:
            events.append((bar * 16, 3, None, None))  # a style without the pad: let the last one go
    for sx, ch, pitch, role in sorted(events, key=lambda e: (e[0], e[1])):
        if solo is not None and ch != solo:
            continue
        if role is None:
            chans[ch].off(sx * unit)
        else:
            record = kit[role][0]
            chans[ch].note(sx * unit, pitch + record.get("note_offset", 0), record)
    end = bars * 16 * unit
    for ch in chans:
        ch.off(end)
    return sorted(writes, key=lambda w: w[0]), end, bars


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("abc", type=Path)
    cli.add_argument("tunes", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--unit", type=int, help="driver ticks per sixteenth (default: the score's tempo; 9 = the Tim tunes)")
    cli.add_argument("--bars-per-section", type=int, default=8)
    cli.add_argument("--levels", action="store_true", help="also print each channel's loudness alone")
    cli.add_argument("--lead", help='the melody instrument for the whole tune: "TUNE:PATCH" or "gm:BANK:PROGRAM"')
    cli.add_argument("--skip-bars", type=int, default=0, help="leave out the score's first bars (1 = the pickup bar)")
    cli.add_argument("--audition", nargs="+", metavar="LEAD",
                     help="instead of the tune: 4 bars with each of these leads in turn, a second of silence between")
    args = cli.parse_args()
    unit = args.unit or max(1, round(TICK_HZ * 60 / (4 * score_tempo(args.abc))))
    if args.audition:
        pcm, at = b"", 0.0
        for spec in args.audition:
            writes, end, _ = arrange(args.abc, args.tunes, unit, args.bars_per_section, lead=spec,
                                     skip_bars=args.skip_bars, only_bars=4)
            clip = oplchip.render(writes, TICK_HZ, seconds=end / TICK_HZ + 0.5) + bytes(4 * 44100)
            print(f"{int(at // 60)}:{at % 60:04.1f}  {spec}")
            pcm += clip
            at += len(clip) / 4 / 44100
        oplchip.save_wav(pcm, args.out)
        print(f"-> {args.out}")
        return
    writes, end, bars = arrange(args.abc, args.tunes, unit, args.bars_per_section, lead=args.lead, skip_bars=args.skip_bars)
    oplchip.save_wav(oplchip.render(writes, TICK_HZ, seconds=end / TICK_HZ + 1.5), args.out)
    print(f"{bars} bars, {end / TICK_HZ:.1f} s at {60 * TICK_HZ / (4 * unit):.0f} BPM (16th = {unit} ticks) -> {args.out}")
    if args.levels:
        import numpy as np

        for ch, name in enumerate(("bass+kick", "melody", "counter+drums", "pad")):
            solo, _, _ = arrange(args.abc, args.tunes, unit, args.bars_per_section, solo=ch, lead=args.lead,
                                 skip_bars=args.skip_bars)
            pcm = np.frombuffer(oplchip.render(solo, TICK_HZ, seconds=30, rate=22050), np.int16).astype(float)
            print(f"  ch{ch} {name:14} rms {np.sqrt((pcm ** 2).mean()):6.0f}")


if __name__ == "__main__":
    main()
