# AdLib tools

Experiments toward AdLib (OPL2 FM) music in Generation Station. Not part of the app yet. Build the native parts and the
Python environment first (Linux or WSL):

```sh
tools/adlib/build.sh
```

It fetches libADLMIDI (LGPL-2.1, includes Nuked OPL3) and abcMIDI at pinned commits into `vendor/` and builds into
`build/`; both folders and `.venv/` are ignored.

| Tool | What it does |
|---|---|
| `arrange_abc.py` | A YuE2 `melody.abc` to an arranged MIDI (lead, bass, off-beat chords, drums) rendered through libADLMIDI's emulated OPL2 with a DOS-era instrument bank |
| `lemdat.py` | Unpacks Lemmings `.DAT` files |
| `lemdrv.py` | Runs the Lemmings AdLib driver in an x86 emulator and exports each tune as per-channel MIDI, chip-write JSON and (with `--wav`) audio |
| `lemstyle.py` | A melody arranged with the Lemmings habits (bass and kick, hi-hat and snare between chord tones, a held tone, lead instrument changes) and rendered through Nuked OPL3 with the game's instruments, read from `lemdrv.py`'s exports |
| `oplchip.py` | Renders OPL register streams through Nuked OPL3 and reads them back as notes |

The Lemmings music format and what is known about it: [docs/lemmings-adlib-format.md](../../docs/lemmings-adlib-format.md).
Game files and everything extracted from them stay out of the repository.

```sh
cd tools/adlib
.venv/bin/python lemdrv.py /path/to/ADLIB.DAT /mnt/d/ai/outputs/adlib-trial/lemmings-tunes --wav
.venv/bin/python lemstyle.py /path/to/melody.abc /mnt/d/ai/outputs/adlib-trial/lemmings-tunes out.wav
.venv/bin/python arrange_abc.py /path/to/melody.abc out_dir --bank 0 --lead 80
```
