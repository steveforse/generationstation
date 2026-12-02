"""Read a General MIDI instrument from one of libADLMIDI's built-in DOS-era banks, in oplchip's patch-record form.

    python fmbank.py BANK PROGRAM      # e.g. 0 110: the Fat Man (Miles AIL) Fiddle

Only two-operator instruments are returned; the record has the keys oplchip.notes() gives ("20+00" modulator, "20+03"
carrier, ... "C0"), plus "note_offset" (semitones the bank shifts the instrument by).
"""
import ctypes
import sys
from pathlib import Path

LIB_PATH = Path(__file__).resolve().parent / "build" / "libADLMIDI.so"


class Operator(ctypes.Structure):
    _fields_ = [("avekf_20", ctypes.c_uint8), ("ksl_l_40", ctypes.c_uint8), ("atdec_60", ctypes.c_uint8),
                ("susrel_80", ctypes.c_uint8), ("waveform_E0", ctypes.c_uint8)]


class Instrument(ctypes.Structure):
    _fields_ = [("version", ctypes.c_int), ("note_offset1", ctypes.c_int16), ("note_offset2", ctypes.c_int16),
                ("midi_velocity_offset", ctypes.c_int8), ("second_voice_detune", ctypes.c_int8),
                ("percussion_key_number", ctypes.c_uint8), ("inst_flags", ctypes.c_uint8),
                ("fb_conn1_C0", ctypes.c_uint8), ("fb_conn2_C0", ctypes.c_uint8), ("operators", Operator * 4),
                ("delay_on_ms", ctypes.c_uint16), ("delay_off_ms", ctypes.c_uint16)]


class Bank(ctypes.Structure):
    _fields_ = [("pointer", ctypes.c_void_p * 3)]


class BankId(ctypes.Structure):
    _fields_ = [("percussive", ctypes.c_uint8), ("msb", ctypes.c_uint8), ("lsb", ctypes.c_uint8)]


def bank_names():
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.adl_getBankNames.restype = ctypes.POINTER(ctypes.c_char_p)
    names = lib.adl_getBankNames()
    return [names[i].decode() for i in range(lib.adl_getBanksCount())]


def instrument(bank, program):
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.adl_init.restype = ctypes.c_void_p
    lib.adl_init.argtypes = [ctypes.c_long]
    lib.adl_setBank.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.adl_getBank.argtypes = [ctypes.c_void_p, ctypes.POINTER(BankId), ctypes.c_int, ctypes.POINTER(Bank)]
    lib.adl_getInstrument.argtypes = [ctypes.c_void_p, ctypes.POINTER(Bank), ctypes.c_uint, ctypes.POINTER(Instrument)]
    lib.adl_close.argtypes = [ctypes.c_void_p]
    dev = lib.adl_init(44100)
    try:
        if lib.adl_setBank(dev, bank) < 0:
            raise ValueError(f"no bank {bank}")
        handle, ins = Bank(), Instrument()
        if lib.adl_getBank(dev, ctypes.byref(BankId(0, 0, 0)), 0, ctypes.byref(handle)) < 0 or \
                lib.adl_getInstrument(dev, ctypes.byref(handle), program, ctypes.byref(ins)) < 0:
            raise ValueError(f"bank {bank} has no program {program}")
    finally:
        lib.adl_close(dev)
    if ins.inst_flags & 0x07:
        raise ValueError(f"bank {bank} program {program} is a four-operator, paired or blank instrument")
    carrier, modulator = ins.operators[0], ins.operators[1]  # libADLMIDI (WOPL) order: carrier first
    record = {}
    for base, field in ((0x20, "avekf_20"), (0x40, "ksl_l_40"), (0x60, "atdec_60"), (0x80, "susrel_80"), (0xE0, "waveform_E0")):
        record[f"{base:02X}+00"] = getattr(modulator, field)
        record[f"{base:02X}+03"] = getattr(carrier, field)
    record["C0"] = ins.fb_conn1_C0
    record["note_offset"] = ins.note_offset1
    return record


if __name__ == "__main__":
    b, p = int(sys.argv[1]), int(sys.argv[2])
    print(bank_names()[b], "program", p, instrument(b, p))
