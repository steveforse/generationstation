# Where this copy comes from

A vendored copy of ArcticWinterSturm's OpenCode Free-Tier Shim (MIT, see `LICENSE`):
https://github.com/ArcticWinterSturm/opencode-compat-shim, commit `4ec854a` (2026-09-28).

Generation Station starts and stops it from the Host settings page (`backend/generationstation/opencode_shim.py`), so it needs
these changes to the upstream files:

- `opencode_proxy.py`: a `--host` option (default 127.0.0.1) for the address it listens on.
- `start.sh` (new) and `start_proxy.ps1`: take a port and an address, and record the shim's process ID in
  `.run/shim-<port>.pid`, so the app stops only a shim it started.
- `test_proxy.sh`: local edits by the owner.

The upstream history is kept outside this repository, in `C:\ai\opencode-compat-shim.upstream.git` on the desktop.
