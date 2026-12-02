"""Run the Lemmings AdLib music driver in an x86 emulator and export every tune (see docs/lemmings-adlib-format.md).

    python lemdrv.py ADLIB.DAT out_dir [--tunes 1-21] [--wav]

ADLIB.DAT is the game's file (unpacked here with lemdat.py). For each tune: NN-Name.mid (one track per chip channel,
the tune's most common note spacing = one eighth note), NN-Name.json (the chip writes, tick rate, time unit, loop point, patches) and with --wav an
NN-Name.wav of one pass through Nuked OPL3. Playback ends where the sequencer state first repeats (the loop point).
"""
import argparse
import itertools
import json
import struct
from pathlib import Path

import lemdat
import oplchip
from unicorn import UC_ARCH_X86, UC_HOOK_INSN, UC_MODE_16, Uc
from unicorn.x86_const import (
    UC_X86_INS_IN,
    UC_X86_INS_OUT,
    UC_X86_REG_AX,
    UC_X86_REG_CS,
    UC_X86_REG_DS,
    UC_X86_REG_ES,
    UC_X86_REG_IP,
    UC_X86_REG_SP,
    UC_X86_REG_SS,
)

TICK_HZ = 1193182 / 16384  # the PC timer at divisor 0x4000: 72.83 Hz (measured against a game recording)
SEG, STACK_SEG, RET_SEG = 0x1000, 0x3000, 0x4000
CHANNELS, CHANNEL_SIZE = 0x5AC, 0x14
UNIT_TICKS, UNIT_COUNTER = 0xB6A, 0xB6B  # the time unit (ticks) note lengths are counted in, and its countdown
NAMES = ["", "Awesome", "BeastI", "BeastII", "CanCan", "Doggie", "Lemming1", "Lemming2", "Lemming3", "Menace", "Mountain",
         "Ten Lemmings", "Tim1", "Tim2", "Tim3", "Tim4", "Tim5", "Tim6", "Tim7", "Tim8", "Tim9", "Tim10"]


class Driver:
    """The driver loaded at SEG:0, called like its interrupt: AH = function, AL = argument."""

    TICK, DETECT, SILENCE, START_TUNE, EFFECT = range(5)

    def __init__(self, code):
        self.uc = Uc(UC_ARCH_X86, UC_MODE_16)
        self.uc.mem_map(0, 0x100000)
        self.uc.mem_write(SEG * 16, code)
        self.uc.mem_write(RET_SEG * 16, b"\xf4")  # hlt, where the iret returns to
        self.writes, self.index, self.tick = [], 0, 0
        self.uc.hook_add(UC_HOOK_INSN, self._out, None, 1, 0, UC_X86_INS_OUT)
        self.uc.hook_add(UC_HOOK_INSN, lambda *_: 0, None, 1, 0, UC_X86_INS_IN)  # status port: never busy

    def _out(self, _uc, port, _size, value, _data):
        if port == 0x388:
            self.index = value & 0xFF
        elif port == 0x389:
            self.writes.append((self.tick, self.index, value & 0xFF))

    def call(self, ah, al=0):
        sp = 0xFFF0
        self.uc.mem_write(STACK_SEG * 16 + sp, struct.pack("<HHH", 0, RET_SEG, 0x0202))  # ip, cs, flags
        for reg, value in ((UC_X86_REG_SS, STACK_SEG), (UC_X86_REG_SP, sp), (UC_X86_REG_CS, SEG), (UC_X86_REG_DS, SEG),
                           (UC_X86_REG_ES, SEG), (UC_X86_REG_IP, 0), (UC_X86_REG_AX, (ah << 8) | al)):
            self.uc.reg_write(reg, value)
        self.uc.emu_start(SEG * 16, RET_SEG * 16, count=2_000_000)
        return self.uc.reg_read(UC_X86_REG_AX) & 0xFF

    def byte(self, offset):
        return self.uc.mem_read(SEG * 16 + offset, 1)[0]

    def state(self):
        """Everything the sequencer carries from tick to tick: the nine channel records and the step counter."""
        return bytes(self.uc.mem_read(SEG * 16 + CHANNELS, 9 * CHANNEL_SIZE)) + bytes([self.byte(UNIT_COUNTER)])


def play(code, tune, max_ticks=40000):
    """(writes, unit ticks, loop_start, loop_end): ticks run until the sequencer state repeats one seen before."""
    drv = Driver(code)
    drv.call(Driver.SILENCE)
    drv.call(Driver.START_TUNE, tune)
    seen = {}
    for tick in range(max_ticks):
        drv.tick = tick
        drv.call(Driver.TICK)
        state = drv.state()
        if state in seen:
            return [w for w in drv.writes if w[0] < tick], drv.byte(UNIT_TICKS), seen[state], tick
        seen[state] = tick
    return drv.writes, drv.byte(UNIT_TICKS), None, max_ticks


def common_spacing(found):
    """The most common gap between successive notes on a channel, in ticks: taken as the tune's eighth note."""
    from collections import Counter

    gaps = Counter()
    for ch in {n[2] for n in found}:
        starts = sorted(n[0] for n in found if n[2] == ch)
        gaps.update(b - a for a, b in itertools.pairwise(starts) if b > a)
    return gaps.most_common(1)[0][0] if gaps else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("dat", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--tunes", default="1-21")
    cli.add_argument("--wav", action="store_true")
    args = cli.parse_args()
    first, _, last = args.tunes.partition("-")
    code = lemdat.unpack(args.dat)[0]
    args.out.mkdir(parents=True, exist_ok=True)
    for tune in range(int(first), int(last or first) + 1):
        writes, unit, loop_start, loop_end = play(code, tune)
        found, hits, patches = oplchip.notes(writes)
        stem = f"{tune:02d}-{NAMES[tune].replace(' ', '')}"
        eighth = common_spacing(found)
        oplchip.write_midi(found, hits, args.out / f"{stem}.mid", 2 * eighth, round(2 * eighth / TICK_HZ * 1e6))
        record = {"tune": tune, "name": NAMES[tune], "tick_hz": TICK_HZ, "unit_ticks": unit, "eighth_ticks": eighth,
                  "loop": {"start_tick": loop_start, "end_tick": loop_end}, "channels_used": sorted({n[2] for n in found}),
                  "patches": patches, "writes": writes}
        (args.out / f"{stem}.json").write_text(json.dumps(record))
        if args.wav:
            oplchip.save_wav(oplchip.render(writes, TICK_HZ, seconds=loop_end / TICK_HZ), args.out / f"{stem}.wav")
        length = f"{loop_end / TICK_HZ:5.1f} s" if loop_start is not None else "no loop found"
        print(f"{stem:16} unit {unit:2d} ticks, eighth {eighth:2d} ticks = {eighth // unit if eighth % unit == 0 else eighth / unit} units"
              f" ({60 * TICK_HZ / (2 * eighth):5.1f} BPM)"
              f"  {length}, loops to {loop_start}  notes {len(found):5d}  channels {record['channels_used']}  patches {len(patches)}")


if __name__ == "__main__":
    main()
