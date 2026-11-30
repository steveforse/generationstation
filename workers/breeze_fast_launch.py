"""Starts BreezeBlue's server (breeze_infer.api) with its fast profile unfrozen. Run in WSL with the breeze-tts
environment's Python from the breeze-tts checkout, with the server's own arguments.

Breeze's configs/fast.json freezes the CUDA graphs after warm-up, and its unguided (CFG 1) prompt graphs stop at 256
tokens, so a plain clone with a few seconds of sample was refused ("backbone prefill CUDA graph (1, 416) was not
declared in the warmup profile"). Unfrozen, a shape the warm-up did not cover is captured on first use instead.
"""
import json
import os
import sys
import tempfile
from pathlib import Path


def main():
    sys.path.insert(0, os.getcwd())
    import breeze_infer.api as api

    profile = json.loads(Path(api.FAST_CONFIG).read_text(encoding="utf-8"))
    profile["service"]["freeze_after_warmup"] = False
    path = Path(tempfile.gettempdir()) / f"gs-breeze-fast-{os.getpid()}.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    api.FAST_CONFIG = path
    sys.argv = ["breeze_infer.api", *sys.argv[1:]]
    api.main()


if __name__ == "__main__":
    main()
