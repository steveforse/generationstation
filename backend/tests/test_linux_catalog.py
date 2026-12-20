import json
from pathlib import Path

from generationstation.runtimes import parse_catalog

ROOT = Path(__file__).resolve().parents[2]
LINUX_TEXT = (ROOT / "runtimes.linux.example.json").read_text(encoding="utf-8")
LINUX = parse_catalog(json.loads(LINUX_TEXT))
WINDOWS = parse_catalog(json.loads((ROOT / "runtimes.example.json").read_text(encoding="utf-8")))


# Removed from the Linux desktop on 2026-12-17 to free disk space (docs/setup-linux.md, "Removed models").
REMOVED = {"glm53_flash", "inkling2", "ace_step", "minimax_music", "ltx_video", "wan_video",
           "decide_torchcast", "decide_torchcast_31b", "decide_pplx", "decide_h2o"}


def test_the_linux_desktop_offers_every_model_the_windows_desktop_did_but_the_removed_ones():
    assert set(WINDOWS.runtimes) - REMOVED <= set(LINUX.runtimes)  # and more: Krea 2 came after the move
    assert not REMOVED & set(LINUX.runtimes)


def test_the_linux_catalog_names_only_linux_paths():
    assert "C:\\\\" not in LINUX_TEXT and "D:\\\\" not in LINUX_TEXT and ".exe" not in LINUX_TEXT
    assert "/home/YOU/" in LINUX_TEXT  # a placeholder, as the Mac catalog's /Users/YOU


def test_the_5090_estimates_cover_what_was_measured_and_fit_beside_the_headroom():
    # Measured 2026-12-05 on the empty RTX 5090 (31.4 GiB free; the host keeps 2 GiB): Drama 3 NVFP4 held 29.2 GiB.
    # An estimate below the measurement would let a start through that cannot fit.
    drama = LINUX.runtimes["fish_drama3"].presets["nvfp4"].estimate.gpu_min_free_gib
    assert 29.2 <= drama[0] <= 31.4 - 2
