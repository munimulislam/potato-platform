# Potato GxE Platform

One platform for Teagasc potato variety trials: trial Excel files go in, and clean data, trained models, variety rankings and answers in plain English come out. Everything runs on Teagasc machines. No trial data leaves the building and no cloud AI service is used.

```
 Excel trial files ──► Ingestion (dlt) ──► Postgres ──► dbt models ──► ML training (MLflow)
                                              │                              │
                                              ▼                              ▼
                     SolanumAI web app: Models · Data Explorer · Chat agent (local LLM + R)
                     Dagster: runs, schedules and checks everything, with full history
```

## What it does

| Part | What a user gets |
|---|---|
| Ingestion | Drop an Excel trial file in the incoming folder. It is validated and loaded within minutes; bad rows go to quarantine, not into the analysis. |
| Transformation (dbt) | One cleaned, tested table of every plot (`intermediate.int_trials`), plus long tables for ranking. Out-of-range values are removed by rules in `trait_dictionary`. |
| ML | Overall Appearance (OA) model, chosen by a fair comparison of 6 model types against 2 baselines, tuned, tracked in MLflow, served with SHAP explanations. Ready for yield. |
| SolanumAI | Web app: single and Excel batch predictions, model performance, a filterable data explorer with CSV export, and a chat agent. |
| Chat agent | Answers questions about the trials with read-only SQL, and ranks varieties with a REML/BLUP mixed model (R statgenGxE). |
| Dagster | One place to see and re-run every step, with data checks before a model is trained. |

## Quick start (development machine)

Full steps, from installing the tools to using the app: [docs/MANUAL.md](docs/MANUAL.md).

```bash
git clone <repo-url> potato-platform && cd potato-platform
uv run python scripts/make_secrets.py dev          # once per machine
just build && just up                               # or the docker compose commands in the manual
```

Then open:

| URL | Service |
|---|---|
| http://localhost:8000 | SolanumAI (sign in with `secrets/dev/app-login-password`) |
| http://localhost:3000 | Dagster |
| http://localhost:5000 | MLflow |

## Documentation

| Document | For whom | Contents |
|---|---|---|
| [docs/MANUAL.md](docs/MANUAL.md) | Everyone | Install, start, use every app, run the ML workflow, back up, fix common problems |
| [docs/DESIGN.md](docs/DESIGN.md) | IT, developers | Architecture, data flow, security model, design decisions and their trade-offs |
| [docs/REFERENCE.md](docs/REFERENCE.md) | IT, developers | Containers, ports, volumes, secrets, every environment variable, HTTP API, Dagster assets, every CLI argument |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Management | What is done, what is not, what comes next, and what it saves |
| [docs/YIELD_FEATURES.md](docs/YIELD_FEATURES.md) | Scientists | Which columns can predict yield, which leak the answer, and what data to add |
| [presentation/slides.txt](presentation/slides.txt) | Handover meeting | Slide text |

## Repository layout

```
potato-platform/
├── apps/
│   ├── pipeline/        Dagster code location "potato_pipeline": ingestion, dbt, ML assets
│   ├── dbt/             dbt project (transformation/): staging, intermediate, seeds
│   └── solanumai/       FastAPI + HTMX web app
├── packages/
│   ├── potato_core/         shared helpers
│   ├── potato_data_agent/   chat agent library: tools run_sql, describe_data, rank_varieties (R)
│   └── potato_ml/           ML library: tasks, models, CV, tuning, MLflow tracking, train CLI
│                            experiments/oa/  the OA experiments of the paper
├── docker/              Dockerfiles, Postgres init (roles, schemas, grants), with-secrets.sh
├── scripts/             make_secrets.py
├── compose.yaml         all services; compose.dev.yaml / compose.prod.yaml add per-environment settings
├── .env.dev / .env.prod non-secret settings (no passwords)
├── secrets/<env>/       one file per password (git-ignored, never in images)
└── justfile             short commands for everything in the manual
```

## Status

Version 1.0.0 candidate, handed over on 1 December 2026. See [docs/ROADMAP.md](docs/ROADMAP.md).

Author: Md Munimul Islam (MdMunimul.Islam@teagasc.ie)
