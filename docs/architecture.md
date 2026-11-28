# Architecture

How Generation Station fits together. The contracts and the capacity policy are in [plan.md](plan.md), the plugin and worker interface in [plugins.md](plugins.md), and the current state of the project in [context.md](context.md).

```
browser ──HTTP, bearer token──▶ API (FastAPI) ──▶ PostgreSQL (container)
                                    ├─▶ model servers and workers, one process per model
                                    ├─▶ host telemetry (RAM, GPU, per-model memory)
                                    └─▶ hosted gateways (optional, chat only)
```

## The host

The API, the database and the models live on one computer, the host, so memory readings describe the real machine. The API runs natively (not in a container) so it sees the physical RAM and GPUs; PostgreSQL runs in a container. A browser on any machine connects over HTTP with a bearer token; each saved host in the browser has its own connection, and the dashboard works on one host at a time.

## The API (`backend/generationstation/`)

- **Telemetry** (`telemetry.py`, `process_memory.py`): timestamped RAM and per-GPU readings and each running model's share. Unknown or stale readings are reported as such and never count as free memory.
- **Admission and lifecycle** (`admission.py`, `lifecycle.py`, `process_worker.py`): a start is checked against live readings, the model's estimate, a headroom and what other starts have reserved, all inside one scheduler lock and for every client, so the browser's disabled button is only a hint. The supervisor launches only what a plugin describes, tracks the process tree it owns, re-adopts a running model after an API restart and stops only what it owns.
- **Catalog and plugins** (`runtimes.py`, `plugins/`): `runtimes.json` lists the models for this host and each entry names a plugin by `kind`. A plugin supplies its settings, memory estimate, launch description, readiness probe and, for generators, the form and what each tab can take.
- **Generation** (`generation.py`, `uploads.py`, `voices.py`): jobs for generator models are validated against the plugin's form, stored in PostgreSQL, run by a worker and kept with the settings the worker actually used. Files are served only from the job's own folder.
- **Chat** (`chat.py`, `chat_tools.py`, `make_*.py`, `speak.py`, `transcribe_tool.py`): a turn runs on the host and streams to the browser, so it finishes if the browser leaves. The chat model has tools to check and start models, make things with the running ones, read logs, find earlier results and search the web. `providers.py` adds optional hosted models from an OpenAI-compatible gateway; their token is only named, read from the environment when a request is made.
- **Settings and logs** (`host_settings.py`, `logs.py`): the web search address, the hosted providers and the start and stop logs.

## Models and workers (`workers/`)

A language model runs as its own server (Basalt, Strata or oMLX). Every other model runs in a small worker in its own Python environment, so model dependencies never mix with the app's. A worker speaks one HTTP protocol (`GET /health`, `POST /generate`, `GET /jobs/{id}`, `workers/gs_worker.py`) and writes its files to `<output dir>/<job id>/`. Meeting notes is a worker that starts other models through the API in turn.

## The dashboard (`frontend/src/`)

React, TypeScript and Vite. One `HostSession` per saved host (`session.ts`, `store.ts`) holds the telemetry stream, the catalog, the jobs and the actions. Models of one kind share a page (`pages/`, `useConsolidated.ts`, `roleDraft.ts`): a dropdown over the running ones, with what the person typed carried across by role. The pages are built from the plugin's declarations, so a new model appears without new page code.

## Data

- **PostgreSQL**: models and their state, operations, reservations, generation jobs, conversations and messages, and app settings (schema changes only through Alembic migrations in `backend/migrations`).
- **Files, outside the database and Git**: model weights, generated outputs, uploads, saved voices and chat files (the runtime folder), and the logs.
- **Local configuration, not committed**: `.env` (the database URL and API token) and `runtimes.json`. Templates are `runtimes.example.json` (Windows desktop) and `runtimes.mac.example.json` (Mac).

## Repository layout

| Path | What is in it |
| --- | --- |
| `backend/` | The API, plugins, admission, telemetry, migrations and tests |
| `frontend/` | The dashboard and its Playwright tests |
| `workers/` | One worker per generator model, and the meeting-notes pipeline |
| `scripts/` | `init_env.py`, which creates the private `.env` |
| `compose.yaml` | PostgreSQL for the app, bound to loopback |
| `docs/` | These documents |
