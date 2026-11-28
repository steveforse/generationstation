# Generation Station

A browser dashboard for running AI models on your own machine. Start and stop models from a web page, get refused when one will not fit in memory, and use them from the same place. Everything runs locally unless you point it at a hosted model.

![The Overview page: the host's memory and every model, grouped like the sidebar](docs/images/overview.png)

## What it does

- **Models.** One card per model with its presets, memory estimate and Start or Stop. The host API checks every start against live RAM and GPU memory, and an unknown or stale reading never allows one.
- **Chat.** Talk to a local text model, or to a hosted one (such as Claude through LiteLLM) set up in Host settings. Attach files or earlier results. The chat can make things with the other running models, search the web and read pages.
- **Generators.** Images, Music, Speech, Video, Transcription and Decision pages, each over every running model of its kind, with a queue and a results list that keeps the settings of each result.
- **Meeting notes.** A recording or transcript becomes a transcript with speakers, a summary, action items and decisions, all editable afterwards.
- **Licences.** Each model carries a licence verdict (work use, conditions, personal only) and the Models page can filter by it. These are plain-words readings, not legal advice.

You can browse the dashboard from any machine on your network or tailnet; only the host needs the models. No model weights are in this repository.

## Set up

| Host | Guide |
| --- | --- |
| Windows 11 desktop with an NVIDIA card | [docs/development.md](docs/development.md) |
| Apple-silicon Mac | [docs/setup-macos.md](docs/setup-macos.md) |

On Windows you need Docker Desktop with Compose, [uv](https://docs.astral.sh/uv/getting-started/installation/), [Node.js 24 LTS](https://nodejs.org/en/about/previous-releases) and PowerShell. From the repository root:

```powershell
uv python install 3.12
uv sync --locked --project backend --python 3.12
uv run --project backend python scripts/init_env.py
docker compose up -d --wait db
uv run --locked --project backend alembic -c backend/alembic.ini upgrade head
uv run --locked --project backend uvicorn generationstation.app:create_app --factory --host 0.0.0.0 --port 8000
```

In a second terminal: `cd frontend; npm ci; npm run dev`. Open the URL Vite prints, enter the host address and the token from `.env`, and you have a dashboard with no models. Copy `runtimes.example.json` to `runtimes.json` (`runtimes.mac.example.json` on a Mac), fix the paths and add models following the guide for your host. Never put the token in a URL or share `.env`.

To stop, press Ctrl+C in both terminals and run `docker compose down` (not `-v`, which erases the database).

## How it fits together

```
browser ──HTTP, bearer token──▶ API (FastAPI) ──▶ PostgreSQL (container)
                                    ├─▶ model servers and workers, one process per model
                                    └─▶ host telemetry (RAM, GPU, per-model memory)
```

A model is a plugin (`backend/generationstation/plugins/`) plus an entry in your `runtimes.json`, which is yours and not committed. Media models run in small workers (`workers/`) in their own Python environments. See [docs/plugins.md](docs/plugins.md).

## Documentation

| Document | Read it for |
| --- | --- |
| [docs/setup-macos.md](docs/setup-macos.md) | Setting up and running on a Mac, every model's install |
| [docs/development.md](docs/development.md) | Windows setup, migrations, tests, backups, remote access |
| [docs/plugins.md](docs/plugins.md) | Adding a model |
| [docs/context.md](docs/context.md) | The current state, decisions and open questions |
| [docs/model-notes.md](docs/model-notes.md) | Measurements for each model |
| [docs/plan.md](docs/plan.md) | Architecture |
| [docs/ui-redesign.md](docs/ui-redesign.md) | The dashboard's design |
| [AGENTS.md](AGENTS.md) | Guidance for AI coding assistants |

## Tests

```sh
uv run --locked --project backend pytest backend/tests -m "not database"
uv run --locked --project backend ruff check backend
cd frontend && npm ci && npx playwright install chromium && npx tsc -b && npx playwright test
```

Model weights, generated outputs, credentials, `.env` and `runtimes.json` stay out of Git. Do not put real names, recordings or transcripts from your own meetings in tests or docs.
