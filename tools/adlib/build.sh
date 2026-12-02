#!/usr/bin/env bash
# Build the AdLib tools' native parts into tools/adlib/build (Linux or WSL; needs git, gcc, cmake, make, uv).
#   build/libnukedshim.so  Nuked OPL3 (from libADLMIDI's source), for rendering chip writes (oplchip.py)
#   build/libADLMIDI.so    the AdLib MIDI player, for arrange_abc.py
#   build/abc2midi         ABC to MIDI, for arrange_abc.py
# and a Python environment in .venv with mido, numpy, unicorn and capstone.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p vendor build

fetch() {  # name url commit
  if [ ! -d "vendor/$1" ]; then
    git init -q "vendor/$1"
    git -C "vendor/$1" fetch -q --depth 1 "$2" "$3"
    git -C "vendor/$1" checkout -q FETCH_HEAD
  fi
}
fetch libADLMIDI https://github.com/Wohlstand/libADLMIDI.git ef1553de2c8e23abc198e46820903a80d2ffab3e
fetch abcmidi https://github.com/sshlien/abcmidi.git 4d0d7e252d0e8203980f450d56b56139d5f163e2

gcc -O2 -shared -fPIC -I vendor/libADLMIDI/src/chips/nuked nuked_shim.c vendor/libADLMIDI/src/chips/nuked/nukedopl3.c \
  -o build/libnukedshim.so
cmake -S vendor/libADLMIDI -B vendor/libADLMIDI/build -DCMAKE_BUILD_TYPE=Release -DlibADLMIDI_SHARED=ON \
  -DlibADLMIDI_STATIC=OFF >/dev/null
cmake --build vendor/libADLMIDI/build -j8 >/dev/null
cp vendor/libADLMIDI/build/libADLMIDI.so* build/
make -C vendor/abcmidi abc2midi >/dev/null
cp vendor/abcmidi/abc2midi build/

uv venv -q .venv
uv pip install -q --python .venv/bin/python mido==1.3.3 numpy unicorn capstone
echo "Built into $(pwd)/build"
