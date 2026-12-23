# Setting up the Linux desktop

The desktop (RTX 5090 at index 0, RTX 4080 at index 1, Ryzen 9 9950X3D, about 123 GiB RAM) moved from Windows 11 to Kubuntu 26.04 on 2026-12-05. This is how it was set up again, with every model of the Windows catalog. The catalog is `runtimes.linux.example.json` (copy it to `runtimes.json` and replace `/home/YOU`). Measurements are in `docs/model-notes.md` ("The desktop on Linux").

## Layout

| What | Where |
|---|---|
| Model weights, generated files | `/mnt/d/ai/models`, `/mnt/d/ai/outputs` (the old Windows `D:` drive, NTFS) |
| Worker Python environments | `~/ai/envs/<name>` (on ext4, not on the NTFS disk) |
| Engines and tools | `~/ai/basalt-0110` (with `~/ai/basalt-0100`, `~/ai/basalt-080`, `~/ai/basalt-090` and `~/ai/basalt-glimmer` kept for a rollback), `~/ai/ace-music`, `~/ai/strata-0228`, `~/ai/tabbyapi`, `~/ai/tools/...` |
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

- **Basalt v0.11.0** (since 2026-12-22 for every Basalt card: Qwen4 35B-A3B, Flash-Next, DeepSeek V4.1, Mistral 5 Nano and Muse Glimmer 1.5; 0.10.0 before, kept in `~/ai/basalt-0100` for a rollback). Each release goes in its own folder, so the previous one can be kept until the new one has been checked through the app:

  ```bash
  git clone https://github.com/jesdga95/basalt.git ~/ai/basalt-0110 && cd ~/ai/basalt-0110 && git checkout v0.11.0
  export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all -DPEER_ADA=ON && cmake --build build -j 28 && uv sync
  ```

  About 3 minutes at `-j 28`. 0.7.0 renamed the `parallel` key to `max-running`; 0.7.2 made `max-running` default to 1 on every model (it was the model's most), so every Basalt card sets `"max-running": 4` in `fixed`. 0.8.0 reads `.basalt` version 3 (packs in parts, and Basalt's 1214 DeepSeek pack) and removed `--kv q4_0` (now `nvfp4`; the app translates the Flash-Next setting), `--kv-pool off` and `--pool-affinity pcores`, none of which the other cards use. `~/ai/basalt-073` (0.7.3) is kept for a rollback.
  - Qwen4 35B-A3B: the main version runs AtomicChat's uncensored pack, `Qwen4-35B-A3B-Uncensored-v6-Repair-NVFP4.basalt` from `AtomicChat/Qwen4-35B-A3B-Uncensored-Basalt` (revision c060f14, 35 GB) in `/mnt/d/ai/models/qwen4-35b-a3b-uncensored`; the 8-bit version runs Basalt's official `Qwen4-35B-A3B-MXFP8.basalt` from `jesdga/Qwen4-35B-A3B-Basalt` (revision fde27ca, 62 GB) in `/mnt/d/ai/models/qwen4-35b-a3b-v2`. Check each file's SHA-256 against the Hub.
  - DeepSeek V4.1: `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (revision 02631ea; the four weight shards of `IQ1_M` plus shard 1, and the `Engram-IQ4_NL` file), converted to `/mnt/d/ai/models/ds41-ista/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M.basalt` (241 GB). Basalt's converter does not expect the separate Engram file, so run it through a wrapper that leaves that file out of `model_sections.check_split`, giving every file with its own `--gguf`, and take the drafter and vision parts from Basalt's Unsloth pack with `--sections-from` (ISTA's drafter is BF16, which Basalt does not read). That pack is `DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt` from `jesdga/DeepSeek-V4.1-Flash-1214-Basalt` (revision 2370588, 260 GB). It and the ISTA downloads were deleted after the conversion was checked (`--verify`), so converting again means downloading both.
  - Mistral 5 Nano: Basalt's official `Mistral-5-Nano-Preview-MXFP4.basalt` from `jesdga/Mistral-5-Nano-Basalt` (revision dfade87, 59 GB) in `/mnt/d/ai/models/mistral-5-nano`; check its SHA-256 against the Hub. It runs on the 5090 alone: Basalt takes only Blackwell cards as its second card.
  - Muse Glimmer 1.5: Meta's `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (revision 10be8b0) in `/mnt/d/ai/models/muse-glimmer-1.5/nvfp4` and its drafter checkpoint in `nvfp4-assistant`, converted with `.venv/bin/python tools/convert/convert.py --checkpoint .../nvfp4 --drafter .../nvfp4-assistant --out /mnt/d/ai/models/muse-glimmer-1.5/basalt-0100/Muse-Glimmer-1.5-30B-NVFP4.basalt` (17.98 GiB, under a minute; `--verify PACK --checkpoint ... --drafter ...` checks it), or downloaded from `jesdga/Muse-Glimmer-1.5-Basalt`. The 5090 alone. (From 2026-12-18 to 12-19 it ran on a local port, `~/ai/basalt-glimmer`, now unused.)
- **Strata 0.2.28** (Flash-Next on the 4080; since 2026-12-06, 0.2.23 before). Download the release's `install.sh` from `https://github.com/Niko1221/Strata/releases/download/v0.2.28/`, read it, and run it with `STRATA_FEED=<that folder> STRATA_DATA_DIR=$HOME/ai/strata-0228 STRATA_BIN_DIR=$HOME/ai/strata-0228/bin sh install.sh` (it checks the checksum and the signed feed and changes no shell profile; the Terminal is 0.1.75.2). Run the `strata launch` commands below with `STRATA_DATA_DIR=$HOME/ai/strata-0228 STRATA_COMPONENTS_DIR=$HOME/ai/strata-0228/components`, so the engine (0.1.73) is fetched into `~/ai/strata-0228/components`, the folder the 4080 card names.
  - Flash-Next: `strata launch --model-path /mnt/d/ai/models/strata/models/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --model iq3_s --data-dir /mnt/d/ai/models/strata --gpu 1 --context 128k --kv int8 --vision off --tune skip --no-tui --yes` fetches the engine, picks the MTP and DFlash2 drafters and writes its run config to `~/.local/share/strata/install/strata-iq3_s.json`. Stop it with `strata launch --stop` and copy that file to `~/ai/strata-0228/flash-next-4080.json`, which the 4080 card's `engine_config` names.

### Pictures, video and music

- `~/ai/envs/qwen-image-worker` (Python 3.12; Qwen Image, Z-Image, MOSS-Image, Krea 2, MiniMax H3): `torch==2.14.1 torchvision==0.29.1` from `$CU130`, then `diffusers==0.43.0 transformers==5.22.2 torchao==0.18.0 peft==0.21.2 accelerate safetensors soundfile av psutil sentencepiece protobuf opencv-python-headless imageio imageio-ffmpeg ftfy`.
- Krea 2 Turbo is gated: accept the Krea 2 Community License on https://huggingface.co/krea/Krea-2-Turbo while signed in, then `~/ai/envs/qwen-image-worker/bin/hf auth login` (the `hf` command is only in that environment; a read token). Download with `snapshot_download` from that environment's Python, not `hf download` with several `--include`/`--exclude` patterns: the CLI reads the second pattern as a file name, and the NTFS drive cannot hold the lock file it then names with a `*`. `krea/Krea-2-Turbo` without `turbo.safetensors` (the same weights in one file) and `images/` into `/mnt/d/ai/models/krea-2-turbo` (34 GB); `e-n-v-y/Krea-2-Pixel-Art` `*.safetensors` into `/mnt/d/ai/models/krea-2-pixel-art` (3 x 74 MB); `Falconsai/nsfw_image_detection` `config.json`, `model.safetensors` and `preprocessor_config.json` into `/mnt/d/ai/models/nsfw-image-detection` (328 MB, the content filter).
- `~/ai/envs/flashvsr-worker` (H3's 1080p upscale): FlashVSR_Plus at b515ffc in `~/ai/tools/FlashVSR_Plus` with `ckpts` a link to `/mnt/d/ai/models/flashvsr-plus`; torch 2.14.1 and torchvision 0.29.1 from `$CU130`, its `requirements.txt` without torch, then `uv pip install --no-deps -e ~/ai/tools/FlashVSR_Plus` and `--no-deps --no-build-isolation -e .../operators/flashvsr_attn` (without it: "triton_block_sparse unavailable").
- `~/ai/envs/yue2-worker` and `~/ai/envs/sheetsage2-worker`, and the five music-tools files in `~/ai/tools/yue2-music-tools`: as in `docs/development.md` (YuE2), with Linux paths.
- ACE Music V1 Flash (since 2026-12-15): `git clone https://github.com/ACE-Music/ACE-Music-V1-Flash.git ~/ai/ace-music && cd ~/ai/ace-music && git checkout v0.2.2 && uv sync --locked --extra pytorch --extra vllm` (torch 2.14 with CUDA 13.0, vLLM 0.34; the Rust `acemusic` program is not needed, the worker drives the Python pipeline). Weights: `ACE-Music/ACE-Music-V1-Flash` (revision 24af681, without `lm-mlx-*` and `assets`, 22 GB) in `/mnt/d/ai/models/ace-music-v1-flash`.
- MOSS-SoundEffect v2.0 (2026-12-12): the MOSS-TTS repository at 6d24d68 in `~/ai/tools/MOSS-TTS`; `uv venv --python 3.12 ~/ai/envs/moss-soundeffect-v2`, then in `MOSS-TTS/moss_soundeffect_v2` with that environment active `uv pip install --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -e ".[torch-cu128]"` (torch 2.9.0+cu128; its own pins, not compatible with the rest of MOSS-TTS) and `uv pip install huggingface_hub`. Weights: `OpenMOSS-Team/MOSS-SoundEffect-v2.0` with `snapshot_download` into `/mnt/d/ai/models/moss-soundeffect-v2` (11 GB: Qwen3 text encoder, 1.3B DiT, DAC VAE). The denoising step is compiled with torch.compile and CUDA graphs; the worker makes a short warm-up sound at start so the compile happens before the first job (`TORCHDYNAMO_DISABLE=1` in the environment turns the compile off if it ever fails).

### Speech

- `~/ai/envs/omnivoice-worker`: torch 2.14.1 and torchaudio 2.11.0 from `$CU130`, `omnivoice==0.2.1 soundfile`, then **`transformers==5.22.2`** (5.26 tries to fetch kernels from the Hub and fails offline). This environment also runs the speech check (Whisper base.en at `/mnt/d/ai/models/whisper-base.en`) for Drama 3, S2 Pro and others.
- `~/ai/envs/qwen3-tts-worker`: the same torch, `qwen-tts==0.1.1 soundfile`.
- Fish Speech (Drama 3 full quality, S2 Pro): `~/ai/fish-speech` at 0f8a12e, Python 3.12, `uv pip install -e ".[cu129]"` with `--extra-index-url https://download.pytorch.org/whl/cu129`. Its `pyaudio` dependency needs PortAudio headers and nothing here uses it: skip it with an override file containing `pyaudio ; sys_platform == 'never'` (`--overrides`). Then **`tensorboard==2.20.0`** (2.22 needs protobuf 6; Fish pins protobuf below 6).
- SGLang-Omni (Drama 3 NVFP4): `~/ai/sglang-omni` at 52aab78e8, Python 3.12, `uv pip install --prerelease=allow -e ".[fishaudio]"`, then `uv pip install pip` and `.venv/bin/flashinfer install-jit-cache-wheel --mode minimal`. The worker applies `workers/patches/*.patch` itself at each start.
- Breeze TTS 2: `~/ai/breeze-tts` at a43d19e, Python 3.12, `uv pip install -r requirements.txt` with `--extra-index-url $CU128 --index-strategy unsafe-best-match` (torch 2.9.1).

### Transcription and meeting notes

- `~/ai/asr-bench/qwen` (Qwen3-ASR and Whisper): Python 3.12, torch 2.8.0 and torchaudio 2.8.0 from `$CU128`, then `qwen-asr soundfile` (transformers 4.57).
- `~/ai/asr-bench/nemo-speech` (Parakeet; Nemotron for meeting notes): NVIDIA's Speech repository at c0fc54e9ea, set up as the Nemotron model card says: Python 3.13, `UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project`, `uv pip install --no-deps -e .`, `uv pip install --no-deps av==19.0.2 opencv-python-headless==5.0.0.93` (vLLM 0.33.0, torch 2.14.0). The first Nemotron start compiles FlashInfer kernels for about 15 minutes; later starts reuse `~/.cache/flashinfer`.
- `~/ai/asr-bench/diar` (DiariZen speaker detection): DiariZen at 844f555 cloned with its submodules to `~/ai/asr-bench/diarizen-src`; Python 3.10, torch 2.8.0 and torchaudio 2.8.0 from `$CU128`, its `requirements.txt`, `-e diarizen-src -e diarizen-src/pyannote-audio`, then torch and torchaudio reinstalled from `$CU128`. Its model `BUT-FIT/diarizen-wavlm-large-s80-md` and `pyannote/wespeaker-voxceleb-resnet34-LM` are in the Hugging Face cache.
- `~/ai/unlimited-svg/.venv`: Python 3.12, `vllm==0.33.0 torch==2.14.0 nvidia-cudnn-cu13==9.24.0.43 openai==3.60.0 pillow==13.0.0 resvg-py`, then the model card's change to vLLM's `deepseek_ocr.py` processor (2048 x 2048, no tiling; the script is in the card's vLLM section).
- `~/ai/envs/sheetsage2-worker` as listed in the catalog.

## Removed models

GLM-5.3 Flash, Inkling 2 Mini (Basalt and Strata), the four decision models (Torchcast 4B and 31B, pplx-decider, H2O-Lightning), ACE-Step 1.5, MiniMax Music 3, LTX-2.5 and Wan 2.2 were removed on 2026-12-17 to free space on `/mnt/d` (their weights deleted, their catalog entries gone; their past results stay in `/mnt/d/ai/outputs`). Their plugins remain for the Mac and Windows catalogs. Left on the system drive, unused: `~/ai/tabbyapi` and `~/ai/envs/exllamav3-worker` (GLM), `~/ai/tools/ACE-Step-1.5`, `~/ai/h2o-vllm` and Strata's Inkling engine component.

## Not set up

- The OpenCode shim's OpenCode program: install the OpenCode CLI and sign in to it on this computer, then make the shim's own environment (`tools/opencode-compat-shim/.venv` with aiohttp). After that, Start beside OpenCode in Host settings runs the shim.
