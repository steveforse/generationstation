# Setting up the Linux desktop

The desktop (RTX 5090 at index 0, RTX 4080 at index 1, Ryzen 9 9950X3D, about 123 GiB RAM) moved from Windows 11 to Kubuntu 26.04 on 2026-12-05. This is how it was set up again, with every model of the Windows catalog. The catalog is `runtimes.linux.example.json` (copy it to `runtimes.json` and replace `/home/YOU`). Measurements are in `docs/model-notes.md` ("The desktop on Linux").

## Layout

| What | Where |
|---|---|
| Model weights, generated files | `/mnt/d/ai/models`, `/mnt/d/ai/outputs` (the old Windows `D:` drive, NTFS) |
| Worker Python environments | `~/ai/envs/<name>` (on ext4, not on the NTFS disk) |
| Engines and tools | `~/ai/basalt-073`, `~/ai/strata-0228`, `~/ai/tabbyapi`, `~/ai/tools/...` |
| Former WSL environments | `~/ai/asr-bench`, `~/ai/fish-speech`, `~/ai/sglang-omni`, `~/ai/breeze-tts`, `~/ai/h2o-vllm`, `~/ai/unlimited-svg` |

The former WSL workers (`*_linux_worker.py`, `h2o_linux.py`, `fish_drama3_worker.py`, `meeting_notes_worker.py`) start their Linux step directly through `workers/linux_step.py`; on Windows the same code goes through `wsl.exe`. Their `distro` options only matter on Windows.

## System

- The NVIDIA driver and the CUDA 13.1 toolkit at `/usr/local/cuda` (not on `PATH`; the scripts that compile kernels add `/usr/local/cuda/bin` themselves). `ffmpeg`, `git`, `cmake`, `ninja`, Docker with Compose, Node.js 24 and npm; `uv` in `~/.local/bin`.
- Your user in the `docker` group (log out and in once after `sudo usermod -aG docker $USER`).
- The weights disk mounted read-write at boot. `/etc/fstab`:

  ```
  UUID=4246D74B46D73E7B  /mnt/d  ntfs3  rw,uid=1000,gid=1000,umask=022,windows_names,noatime,nofail,x-systemd.device-timeout=10s  0  0
  ```

## The app

As in `docs/development.md` (First-time setup), with bash instead of PowerShell: `uv sync --locked --project backend --python 3.12`, `scripts/init_env.py` for a new `.env` (set `GS_HOST_ROLE=desktop`), `docker compose up -d --wait db`, `alembic upgrade head`, then `npm ci` in `frontend`. `bin/gs dev` runs the API and the frontend; `bin/gs restart --keep-models` restarts the API (it reads `runtimes.json` only when it starts); `bin/gs status`.

## Memory to know about

- The host keeps 2 GiB free on each card (`GS_GPU_HEADROOM_BYTES`). The empty RTX 5090 has 31.4 GiB, so the most a model can be granted there is 29.4 GiB.
- The 4080 drives the display: KDE, Firefox and Steam take about 2.4 GiB, and Sunshine (game streaming, set to the 4080's render node `pci-0000:02:00.0` in `~/.config/sunshine/sunshine.conf`) about 0.3 GiB more. Keep Sunshine off the 5090: there it held 0.5 GiB, enough to refuse Drama 3 and GLM-5.3 Flash.
- A game takes memory on whichever card draws it; the host sees it and refuses a model that no longer fits.

## Environments

`U=~/.local/bin/uv`, `CU128=https://download.pytorch.org/whl/cu128`, `CU130=https://download.pytorch.org/whl/cu130`. Each environment's check prints its torch version and `True` for CUDA.

### Text models

- **Basalt v0.7.3** (since 2026-12-12; Qwen4 35B-A3B, Flash-Next and DeepSeek V4.1 on the 5090 or both cards, Inkling Unbound on the 5090). Each release goes in its own folder, so the previous one can be kept for a rollback until the new one has been checked through the app:

  ```bash
  git clone https://github.com/jesdga95/basalt.git ~/ai/basalt-073 && cd ~/ai/basalt-073 && git checkout v0.7.3
  export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DPEER_ADA=ON && cmake --build build -j 28
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
  ```

  About 3 minutes at `-j 28`. 0.7.0 renamed the `parallel` key to `max-running`; 0.7.2 made `max-running` default to 1 on every model (it was the model's most), so every Basalt card sets `"max-running": 4` in `fixed`. No other flag or key was renamed through 0.7.3.
  Qwen4 35B-A3B runs Basalt's packs from `jesdga/Qwen4-35B-A3B-Basalt` (revision fde27ca), `*.basalt` into `/mnt/d/ai/models/qwen4-35b-a3b-v2`: `Qwen4-35B-A3B-NVFP4.basalt` (34 GB, the default version) and `Qwen4-35B-A3B-MXFP8.basalt` (62 GB, the 8-bit version; needs 0.7.2 or later). Check each file's SHA-256 against the model card. The first 46 GB NVFP4 upload was deleted.
- **Strata 0.2.28** (Flash-Next and Inkling 2 Mini on the 4080; since 2026-12-06, 0.2.23 before). Download the release's `install.sh` from `https://github.com/Niko1221/Strata/releases/download/v0.2.28/`, read it, and run it with `STRATA_FEED=<that folder> STRATA_DATA_DIR=$HOME/ai/strata-0228 STRATA_BIN_DIR=$HOME/ai/strata-0228/bin sh install.sh` (it checks the checksum and the signed feed and changes no shell profile; the Terminal is 0.1.75.2). Run the `strata launch` commands below with `STRATA_DATA_DIR=$HOME/ai/strata-0228 STRATA_COMPONENTS_DIR=$HOME/ai/strata-0228/components`, so both engines (0.1.73) are fetched into `~/ai/strata-0228/components`, the folder both 4080 cards name.
  - Flash-Next: `strata launch --model-path /mnt/d/ai/models/strata/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --model iq3_s --data-dir /mnt/d/ai/models/strata --gpu 1 --context 128k --kv int8 --vision off --tune skip --no-tui --yes` fetches the engine, picks the MTP and DFlash2 drafters and writes its run config to `~/.local/share/strata/install/strata-iq3_s.json`. Stop it with `strata launch --stop` and copy that file to `~/ai/strata-0228/flash-next-4080.json`, which the 4080 card's `engine_config` names.
  - Inkling: `strata launch --model-path /mnt/d/ai/models/strata/models/inkling-2-mini/Inkling-2-Mini-SQ-10.strata --data-dir /mnt/d/ai/models/strata --gpu 1 --context 128k --kv fp8 ...` fetches the engine (component `strata-inkling`, into `components/shapes/inkling2`); then stop it. The app writes Inkling's run config itself (the launcher's own config turns the drafter off). From 0.2.25 the Inkling engine keeps conversations on disk (up to 8 GB in `~/.local/state/strata/conversations/`); the 4080 card sets `"conversation_cache_gb": 0`, which turns that off.
- **TabbyAPI over ExLlamaV3** (GLM-5.3 Flash): TabbyAPI at commit 4728158 in `~/ai/tabbyapi`; `~/ai/envs/exllamav3-worker` (Python 3.12) with `torch==2.10.0` from `$CU128`, the release wheel `exllamav3-1.6.7+cu128.torch2.10.0-cp312-cp312-linux_x86_64.whl`, then `uv pip install -e ~/ai/tabbyapi`.

### Pictures, video and music

- `~/ai/envs/qwen-image-worker` (Python 3.12; Qwen Image, Z-Image, MOSS-Image, Krea 2, Wan 2.2, LTX-2.5, MiniMax H3): `torch==2.14.1 torchvision==0.29.1` from `$CU130`, then `diffusers==0.43.0 transformers==5.22.2 torchao==0.18.0 peft==0.21.2 accelerate safetensors soundfile av psutil sentencepiece protobuf opencv-python-headless imageio imageio-ffmpeg ftfy`. Wan needs OpenCV, and `ftfy` for its prompt cleaning (without it every clip fails with "name 'ftfy' is not defined").
- Krea 2 Turbo is gated: accept the Krea 2 Community License on https://huggingface.co/krea/Krea-2-Turbo while signed in, then `~/ai/envs/qwen-image-worker/bin/hf auth login` (the `hf` command is only in that environment; a read token). Download with `snapshot_download` from that environment's Python, not `hf download` with several `--include`/`--exclude` patterns: the CLI reads the second pattern as a file name, and the NTFS drive cannot hold the lock file it then names with a `*`. `krea/Krea-2-Turbo` without `turbo.safetensors` (the same weights in one file) and `images/` into `/mnt/d/ai/models/krea-2-turbo` (34 GB); `e-n-v-y/Krea-2-Pixel-Art` `*.safetensors` into `/mnt/d/ai/models/krea-2-pixel-art` (3 x 74 MB); `Falconsai/nsfw_image_detection` `config.json`, `model.safetensors` and `preprocessor_config.json` into `/mnt/d/ai/models/nsfw-image-detection` (328 MB, the content filter).
- `~/ai/envs/flashvsr-worker` (H3's 1080p upscale): FlashVSR_Plus at b515ffc in `~/ai/tools/FlashVSR_Plus` with `ckpts` a link to `/mnt/d/ai/models/flashvsr-plus`; torch 2.14.1 and torchvision 0.29.1 from `$CU130`, its `requirements.txt` without torch, then `uv pip install --no-deps -e ~/ai/tools/FlashVSR_Plus` and `--no-deps --no-build-isolation -e .../operators/flashvsr_attn` (without it: "triton_block_sparse unavailable").
- `~/ai/envs/yue2-worker` and `~/ai/envs/sheetsage2-worker`, and the five music-tools files in `~/ai/tools/yue2-music-tools`: as in `docs/development.md` (YuE2), with Linux paths.
- ACE-Step 1.5 at ca1e85f in `~/ai/tools/ACE-Step-1.5`, `checkpoints` a link to `/mnt/d/ai/models/ace-step-1.5`, then `uv sync --python 3.12`.

### Speech

- `~/ai/envs/omnivoice-worker`: torch 2.14.1 and torchaudio 2.11.0 from `$CU130`, `omnivoice==0.2.1 soundfile`, then **`transformers==5.22.2`** (5.26 tries to fetch kernels from the Hub and fails offline). This environment also runs the speech check (Whisper base.en at `/mnt/d/ai/models/whisper-base.en`) for Drama 3, S2 Pro and others.
- `~/ai/envs/qwen3-tts-worker`: the same torch, `qwen-tts==0.1.1 soundfile`.
- Fish Speech (Drama 3 full quality, S2 Pro): `~/ai/fish-speech` at 0f8a12e, Python 3.12, `uv pip install -e ".[cu129]"` with `--extra-index-url https://download.pytorch.org/whl/cu129`. Its `pyaudio` dependency needs PortAudio headers and nothing here uses it: skip it with an override file containing `pyaudio ; sys_platform == 'never'` (`--overrides`). Then **`tensorboard==2.20.0`** (2.22 needs protobuf 6; Fish pins protobuf below 6).
- SGLang-Omni (Drama 3 NVFP4): `~/ai/sglang-omni` at 52aab78e8, Python 3.12, `uv pip install --prerelease=allow -e ".[fishaudio]"`, then `uv pip install pip` and `.venv/bin/flashinfer install-jit-cache-wheel --mode minimal`. The worker applies `workers/patches/*.patch` itself at each start.
- Breeze TTS 2: `~/ai/breeze-tts` at a43d19e, Python 3.12, `uv pip install -r requirements.txt` with `--extra-index-url $CU128 --index-strategy unsafe-best-match` (torch 2.9.1).

### Transcription, meeting notes and decision

- `~/ai/asr-bench/qwen` (Qwen3-ASR and Whisper): Python 3.12, torch 2.8.0 and torchaudio 2.8.0 from `$CU128`, then `qwen-asr soundfile` (transformers 4.57).
- `~/ai/asr-bench/nemo-speech` (Parakeet; Nemotron for meeting notes): NVIDIA's Speech repository at c0fc54e9ea, set up as the Nemotron model card says: Python 3.13, `UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project`, `uv pip install --no-deps -e .`, `uv pip install --no-deps av==19.0.2 opencv-python-headless==5.0.0.93` (vLLM 0.33.0, torch 2.14.0). The first Nemotron start compiles FlashInfer kernels for about 15 minutes; later starts reuse `~/.cache/flashinfer`.
- `~/ai/asr-bench/diar` (DiariZen speaker detection): DiariZen at 844f555 cloned with its submodules to `~/ai/asr-bench/diarizen-src`; Python 3.10, torch 2.8.0 and torchaudio 2.8.0 from `$CU128`, its `requirements.txt`, `-e diarizen-src -e diarizen-src/pyannote-audio`, then torch and torchaudio reinstalled from `$CU128`. Its model `BUT-FIT/diarizen-wavlm-large-s80-md` and `pyannote/wespeaker-voxceleb-resnet34-LM` are in the Hugging Face cache.
- `~/ai/h2o-vllm/.venv` (H2O-Lightning): Python 3.12, `vllm==0.30.0` with `--extra-index-url https://wheels.vllm.ai/0.30.0/cu130 --extra-index-url $CU130`, then `transformers==5.20.2 tokenizers==0.23.3`.
- `~/ai/unlimited-svg/.venv`: Python 3.12, `vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 openai==3.60.0 pillow==13.0.0 resvg-py`, then the model card's change to vLLM's `deepseek_ocr.py` processor (2048 x 2048, no tiling; the script is in the card's vLLM section).
- `~/ai/envs/sheetsage2-worker` and the Torchcast, pplx and decision environments as listed in the catalog.

## Not set up

- The OpenCode shim's OpenCode program: install the OpenCode CLI and sign in to it on this computer, then make the shim's own environment (`tools/opencode-compat-shim/.venv` with aiohttp). After that, Start beside OpenCode in Host settings runs the shim.
