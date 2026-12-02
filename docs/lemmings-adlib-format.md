# Lemmings (DOS) AdLib music: file and driver format

Started 2026-12-01. What is known about the music in the PC version of Lemmings, worked out from the game's `ADLIB.DAT` by
running its driver in an emulator and checking the result against a recording of the game (DOSBox Staging, one level).
The tools are in `tools/adlib/` (see its README). The game's files, the extracted tunes and the recordings stay out of
source control; the exports live in `D:\ai\outputs\adlib-trial\`.

Each statement is marked **verified** (checked by running the code or against the recording), **read** (read from the
disassembly, not yet exercised) or **open**.

## Why this exists

Generation Station's AdLib arranger (`tools/adlib/arrange_abc.py`) turns a YuE2 score into AdLib FM music, but its
drums and backing were too plain. Lemmings' 21 tunes are a complete, period-correct example of how AdLib music was
arranged; this document records how to read them so their arranging habits (not the tunes) can inform the arranger.

## Container: the `.DAT` compression (verified)

`ADLIB.DAT` (12,988 bytes) is one compressed section; `TANDYSND.DAT` has the same structure. A file is one or more
sections, each with a 10-byte header:

| Offset | Size | Meaning |
|---|---|---|
| 0 | 1 | Bits used in the first data byte read (the last byte of the section) |
| 1 | 1 | Checksum: XOR of all data bytes |
| 2 | 4 | Unpacked size, big-endian |
| 6 | 4 | Packed size including this header, big-endian |

The data is a bitstream read from its last byte backwards, least significant bit first; values of several bits are
assembled most significant bit first. The output is written from its end backwards. Codes:

| Bits | Meaning |
|---|---|
| `0 0` n:3 | n+1 literal bytes, 8 bits each |
| `0 1` o:8 | copy 2 bytes from o+1 bytes ahead |
| `1 00` o:9 | copy 3 bytes from o+1 ahead |
| `1 01` o:10 | copy 4 bytes from o+1 ahead |
| `1 10` n:8 o:12 | copy n+1 bytes from o+1 ahead |
| `1 11` n:8 | n+9 literal bytes |

`ADLIB.DAT` unpacks to 22,125 bytes with the checksum matching and every packed byte used (`tools/adlib/lemdat.py`).

## What is inside: a music driver with its tunes (verified)

The unpacked data is 16-bit x86 code, "Ad-Lib Music/FX Driver - (c) 1991 Sound Images" ("AdLib Music by Sound Images
(c) 1991"), with the music data after the code. It also carries the text of a test jukebox listing 21 tunes and
effects (A-U for tunes, shifted A-Q for effects). Offsets below are from the start of the unpacked data, which the
driver uses as its segment (CS = DS = ES).

## Driver interface (verified unless marked)

The game calls offset 0 like an interrupt handler (it returns with `iret`), with the function in AH:

| AH | Handler | Function |
|---|---|---|
| 0 | `0x115` | Tick: advance the music and effects one timer tick |
| 1 | `0xA3` | Detect an AdLib (the usual timer test); returns AL = 1 if found |
| 2 | `0x3A` | Silence: write a 27-entry register table from `0x6D`, mark the 9 channels idle |
| 3 | | Request tune AL (1-21) at `[0xED]`; it starts on the next tick. AL 22 or more stops the music |
| 4 | | Request effect AL (1-18) at `[0xF0]`; effects take channels from 8 downward, up to 4 (read) |
| 5 | | Set `[0xEE]`, checked before a tune request is taken (read; meaning open) |

The chip is written through a routine at `0x559` (AX = value:register; port `0x388`, then `0x389`).

**Tick rate (verified):** the game ticks the driver at 72.83 Hz, the PC timer at divisor `0x4000`
(1,193,182 / 16,384). Found by rendering Lemming1 at candidate rates and aligning it with the recording: 72.83 Hz
scored 0.981 (chroma similarity), against 0.952 at 73.0, 0.902 at 72.5 and 0.666 at the VGA rate of 70.09 Hz.

**Rendering needs chip time between writes (verified).** The driver keys a channel off and on again in the same tick
(no tick passes between them). On the hardware its write routine waits after every write, so the chip runs between
them and sees the release; an emulator fed all of a tick's writes at one instant never restarts the note (Nuked OPL3
restarts the envelope only from the release state). `oplchip.render` runs the chip one sample after each write. Before
this fix the renders lost most repeated notes and the match with the recording was only 0.65.

## Starting a tune (read; behaviour verified by emulation)

The tune table at `0xB6C` holds a 16-bit offset per tune number (entry n at `0xB6C + 2n`). A tune header:

| Field | Size | Stored at | Meaning |
|---|---|---|---|
| word | 2 | `[0x5A8]` | open |
| offset | 2 | `[0xB68]` (+`0xB6E`) | probably the instrument table (open) |
| unit | 1 | `[0xB6A]` | ticks per time unit (the reload of the countdown `[0xB6B]`) |
| channels | 1 | | number of channels that follow |
| per channel | 2 each | | offset (+`0xB6E`) of the channel's order list |

All offsets inside the music data are relative to `0xB6E`. Each order list is a list of 16-bit offsets (+`0xB6E`) to
patterns; the channel starts with the first pattern. On start the driver keys every channel off, writes `0x01 = 0x20`
(waveform select on), `0xBD = 0xC0` (deep tremolo and vibrato, **rhythm mode off**), `0x08 = 0x00`, and `0x04 = 0x21`.

## Playing (read; behaviour verified by emulation)

Nine channel records start at `0x5AC`, 20 bytes each (`0x5AC + 0x14 × channel`):

| Offset | Meaning |
|---|---|
| +0x00 | current note |
| +0x01 | countdown to the next event (in time units) |
| +0x08 | word: key-off register write for the channel |
| +0x0A | pointer into the order list |
| +0x0C | pointer into the current pattern |
| +0x10 | state: 0 idle, 1 music, 2 effect (effects advance every tick) |
| +0x11 | note length (units) reloaded into +0x01 |
| +0x13 | cleared by a rest-like event (open) |
| others | open |

Each tick decrements the unit countdown `[0xB6B]`; music channels advance when it reaches 0 (then it reloads from the
tune's unit). A channel whose countdown runs out reads its pattern:

- **byte < `0x80`: a note.** It is stored in +0x00, the channel is keyed off, the note is played (routine `0x349`) and
  the countdown reloads from +0x11.
- **byte ≥ `0x80`: a command**, dispatched at `0x1CE`: `0x80-0xAF` through a jump table at `0x3EA`; `0xB0-0xBF`,
  `0xC0-0xDF` and `0xE0-0xFF` by their own handlers. **What each command does is open.** Likely candidates, from what
  the output does: set the note length, change the instrument, end of pattern (next order entry), end of order list
  (loop).

## The tunes (verified by emulation)

One pass of each tune, ended where the sequencer state first repeats (the loop point). "Eighth" is the most common gap
between a channel's notes, used to set the MIDI tempo; it is a guess at the beat, and Lemming2, Tim5 (likely double)
and Ten Lemmings (likely half) look wrong.

| # | Name | Unit (ticks) | Eighth (ticks) | Length | Channels | Instruments |
|---|---|---|---|---|---|---|
| 1 | Awesome | 7 | 14 | 86.1 s | 0-3 | 8 |
| 2 | BeastI | 8 | 16 | 86.1 s | 0-3 | 7 |
| 3 | BeastII | 7 | 14 | 87.7 s | 0-2 | 5 |
| 4 | CanCan | 6 | 12 | 54.0 s | 0-2 | 5 |
| 5 | Doggie | 5 | 15 | 56.3 s | 0-2 | 7 |
| 6 | Lemming1 | 5 | 15 | 52.7 s | 0-3 | 7 |
| 7 | Lemming2 | 8 | 8 | 105.5 s | 0-2 | 8 |
| 8 | Lemming3 | 7 | 14 | 68.1 s | 0-2 | 6 |
| 9 | Menace | 7 | 14 | 92.3 s | 0-2 | 6 |
| 10 | Mountain | 4 | 20 | 53.3 s | 0-3 | 7 |
| 11 | Ten Lemmings | 9 | 27 | 63.3 s | 0-2 | 6 |
| 12-21 | Tim1-Tim10 | 9 | 18 (Tim5: 9) | 55-111 s | 0-2 or 0-3 | 3-5 |

"Instruments" counts distinct operator settings at key-on (the carrier level, which carries the note's volume, is left
out). Every tune uses only channels 0-3, which leaves 5-8 for effects.

## Arranging habits (verified across the 21 tunes unless marked)

- **Four voices at most.** Every tune uses channels 0-3 only (three in 14 tunes), leaving 4-8 for effects.
- **Every note is held until the next.** A channel's note always lasts exactly until its next note (the ratio of length
  to spacing is 1.00 in every tune); short sounds come from the instrument's envelope, not from early key-offs.
- **No rhythm mode; one drum kit shared by the tunes.** The same instrument settings recur across tunes: a kick
  (feedback 7, carrier attack/decay F/5, played at MIDI 15-31) in Awesome, BeastI, Menace, Ten Lemmings and Tim1-Tim10;
  a noise snare (feedback 7, carrier attack 9, MIDI 69-87) in Lemming1, CanCan, Mountain, Ten Lemmings, Tim2 and Tim4;
  a second snare or tom (feedback 6, MIDI 47-60) in Lemming1, CanCan, Lemming2 and Lemming3; a hi-hat (feedback 7,
  carrier attack B, MIDI 99) in Menace. The roles are read from the settings and where the hits fall, not by ear.
- **Drums share channels with bass and melody.** A channel switches instrument between notes, so drum hits sit in the
  gaps of another part. Three patterns (a bar of eight eighths, `x` a pitched note):
  - Lemming1: channel 0 is a bass pulsing every eighth on one pitch per bar (MIDI 22-30); the lead channel opens bars
    with tom hits and the counter channel with a snare, melody notes filling the rest.
  - Menace: bass in eighths on channel 0; off-beat stabs on channel 1 (`..x...x...x...x.` in sixteenths); channel 2
    alternates melody with hi-hat and kick (`x.H.K.x.x.H.K.H.`).
  - Tim1: the kick replaces the bass note on beats 2 and 4 (`x.x.K.x.x.x.K.x.`), with a second kick ending a phrase.
- **Leads change instrument** during a tune (Lemming1's lead channels use three each, drums included).
- **A held voice** in some tunes: Lemming1's channel 3 holds one note per bar (MIDI 46-54).
- **Off-grid notes** (Lemming1): the unit is 5 ticks and most notes are 3 units; about 30% of lead notes start 1 or 2
  units into a 3-unit group. Whether this is a triplet or swing feel depends on the beat, which is open.

`tools/adlib/lemstyle.py` applies these habits to a melody: Tim1's bass and kick, Menace's hi-hat and snare between
chord tones, a held chord tone, a lead that changes instrument every eight bars, using the kit's instruments read from
the exports at run time.

## Open

- The meaning of each command byte, the instrument record layout, and the order-list end and loop markers.
- The tune header's first word and `[0xEE]`.
- The meter of each tune (the MIDI files guess an eighth from note spacing).
- Effects (function 4) have not been run.
- The game program (`VGALEMMI.EXE`) is PKLITE-compressed; the 72.83 Hz rate was measured, not read from it.
