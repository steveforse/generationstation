"""Unpack a Lemmings .DAT file (one or more compressed sections).

Section header (10 bytes): bits used in the first data byte, XOR checksum of the data, unpacked size (big-endian u32),
packed size including the header (big-endian u32). The data is a bitstream read from its last byte backwards, least
significant bit first, and the output is written from its end backwards.

    python lemdat.py file.dat out_dir
"""
import struct
import sys
from pathlib import Path


def unpack_section(data):
    first_bits, checksum = data[0], data[1]
    unpacked, packed = struct.unpack(">II", data[2:10])
    body = data[10:packed]
    xor = 0
    for b in body:
        xor ^= b
    if xor != checksum:
        raise ValueError(f"checksum mismatch: header {checksum:#x}, data {xor:#x}")

    pos = len(body) - 1
    current, bits_left = body[pos], first_bits

    def bit():
        nonlocal pos, current, bits_left
        if bits_left == 0:
            pos -= 1
            current, bits_left = body[pos], 8
        value = current & 1
        current >>= 1
        bits_left -= 1
        return value

    def bits(n):
        value = 0
        for _ in range(n):
            value = (value << 1) | bit()
        return value

    out = bytearray(unpacked)
    at = unpacked

    def raw(n):
        nonlocal at
        for _ in range(n):
            at -= 1
            out[at] = bits(8)

    def ref(length, offset):
        nonlocal at
        for _ in range(length):
            at -= 1
            out[at] = out[at + offset]

    while at > 0:
        if bit() == 0:
            if bit() == 0:
                raw(bits(3) + 1)
            else:
                ref(2, bits(8) + 1)
        else:
            kind = bits(2)
            if kind == 0:
                ref(3, bits(9) + 1)
            elif kind == 1:
                ref(4, bits(10) + 1)
            elif kind == 2:
                length = bits(8) + 1
                ref(length, bits(12) + 1)
            else:
                raw(bits(8) + 9)
    if pos != 0:
        raise ValueError(f"stopped with {pos} packed bytes unread")
    return bytes(out), packed


def unpack(path):
    data, sections, offset = Path(path).read_bytes(), [], 0
    while offset + 10 <= len(data):
        out, packed = unpack_section(data[offset:])
        sections.append(out)
        offset += packed
    return sections


if __name__ == "__main__":
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, section in enumerate(unpack(sys.argv[1])):
        path = out_dir / f"{Path(sys.argv[1]).stem}.{i}.bin"
        path.write_bytes(section)
        print(path, len(section), "bytes")
