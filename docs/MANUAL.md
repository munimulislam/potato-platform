# User Manual

From an empty machine to a running platform, and how to use every part of it.

- Part A: install and start (IT or the person setting up a machine)
- Part B: use the apps (breeders, scientists, analysts)
- Part C: run and maintain (IT)
- Part D: fix common problems

Conventions:

- Commands are for **Git Bash** on Windows (installed with Git). They also work in a Linux or macOS terminal.
- Run every command from the repository folder (`potato-platform/`) unless the step says otherwise.
- There are two environments. They use the same steps with different settings files, passwords, data volumes and compose override:

  | | `dev` | `prod` |
  |---|---|---|
  | Where | developer workstation or test machine | the shared server |
  | Settings | `.env.dev` | `.env.prod` |
  | Passwords | `secrets/dev/` | `secrets/prod/` |
  | Compose override | `compose.dev.yaml`: source code mounted, auto-reload, Postgres and MLflow ports open on 127.0.0.1 | `compose.prod.yaml`: code inside the images, restart always, internal network |
  | Data volumes | `potato_*_dev` | `potato_*_prod` |

- **Choose the environment once in each new terminal.** Every command in this manual then works for both:

  ```bash
  ENV=dev                 # or: ENV=prod
  DC="docker compose --env-file .env.$ENV -f compose.yaml -f compose.$ENV.yaml"
  ```

- Every task also has a short `just` command (see [the justfile](../justfile)). `just` uses `dev` unless you add `env=prod`, for example `just env=prod up`. `just` is optional; the full command is always shown too.

---

# Part A. Install and start

## A1. What the machine needs

| | Minimum | Recommended (shared server) |
|---|---|---|
| OS | Windows 10/11 64-bit with WSL 2, or Linux (Debian/Ubuntu) | Linux server |
| RAM | 16 GB (8 GB for Docker, 4–5 GB for the LLM) | 32 GB |
| Disk | 30 GB free (images ~8 GB, LLM ~3 GB, data and models) | 100 GB, with backups on separate storage |
| CPU / GPU | 4 cores, x86-64. The chat runs on CPU, slowly | 8+ cores; NVIDIA GPU with 8 GB+ memory for the chat LLM |
| Network | Needed only to download tools, images, packages and the LLM once | |

## A2. Install the tools

Open **PowerShell** (not as administrator unless asked) and install with `winget`. Close and reopen the terminal after installing so the new commands are found.

| Tool | Why | Install | Check |
|---|---|---|---|
| Git for Windows | gets the code; gives you Git Bash | `winget install --id Git.Git -e` | `git --version` |
| Docker Desktop | runs all services | `winget install --id Docker.DockerDesktop -e` | `docker version` and `docker compose version` |
| uv | installs Python and every Python package | `winget install --id astral-sh.uv -e` | `uv --version` |
| Python 3.12.10 | the version the code is pinned to | `uv python install 3.12.10` | `uv run --python 3.12.10 python --version` |
| just (optional) | short commands | `winget install --id Casey.Just -e` | `just --version` |
| Ollama | runs the chat LLM on this machine (A6) | `winget install --id Ollama.Ollama -e` | `ollama --version` |

Notes:

- **You do not need to download Python from python.org.** `uv` downloads the exact version the project needs and keeps it separate from any other Python on the machine. Inside the containers, Python 3.12.10 is already in the images.
- **Docker Desktop:** on first start, accept the WSL 2 backend. In *Settings → Resources*, give it at least 8 GB of memory. Docker must be running (whale icon in the tray) before any `docker` command.
- If `winget` is not available, download the installers from the official sites: git-scm.com, docker.com, docs.astral.sh/uv, just.systems, ollama.com.
- Linux server: install Docker Engine with the compose plugin from docs.docker.com, uv with `curl -LsSf https://astral.sh/uv/install.sh | sh`, and Ollama with the installer from ollama.com (or use the Ollama container, A6).

## A3. Get the code

```bash
cd ~                                   # or any folder you like
git clone <repo-url> potato-platform
cd potato-platform
```

Optional, only if you will run ML experiments or tests on the host (not inside Docker):

```bash
uv sync --all-packages                              # every package, with dev tools (pytest, ruff)
uv sync --package potato-ml --extra experiments     # adds lightgbm, shap, matplotlib for experiments
```

The repository root is a *virtual* uv workspace: it is not a package itself. So every `uv run` names the package it runs in, for example `uv run --package potato-ml ...`.

## A4. Create the secrets (passwords)

Passwords are never stored in Git, in images or in `.env` files. Each one is a file in `secrets/<env>/`, which Git ignores. Docker gives each container only the files it needs, at `/run/secrets/<name>`.

```bash
uv run python scripts/make_secrets.py $ENV          # just env=$ENV secrets
```

This creates 11 files with strong random values and never overwrites an existing one:

```
secrets/<env>/postgres-password    secrets/<env>/agent-password      secrets/<env>/mlflow-password
secrets/<env>/dlt-password         secrets/<env>/app-password        secrets/<env>/session-secret
secrets/<env>/dbt-password         secrets/<env>/app-owner-password  secrets/<env>/app-login-password
secrets/<env>/dagster-password     secrets/<env>/ml-password
```

- `app-login-password` is the password you type to sign in to SolanumAI. Read it with `cat secrets/$ENV/app-login-password`.
- If Docker was started before the files existed, it creates empty *folders* with these names. The script removes such a folder; run it a second time to create the file.
- For production, run the script **on the server** and keep a copy of `secrets/prod/` in Teagasc's password vault. Never reuse a password that was ever written in a file in Git.

## A5. Check the settings

Non-secret settings live in `.env.dev` and `.env.prod`. The defaults work as they are. The ones you may change:

| Setting | Default | Change it when |
|---|---|---|
| `LLM_MODEL` | `qwen3.5:4b` | you want another Ollama model |
| `LLM_BASE_URL` | `http://host.docker.internal:11434/v1` | the LLM runs somewhere else (A6) |
| `AUTH_PASSWORD_ENABLED` | `true` | you only want Microsoft sign-in |
| `MS_CLIENT_ID`, `MS_TENANT`, `ALLOWED_EMAILS` | empty | you turn on Microsoft sign-in (see C7) |
| `MODEL_NAME_OA` | not set (serves `oa_prod`, from `registry.py`) | you want SolanumAI to serve a different registered model, for example a challenger under its own name |
| `AGENT_MAX_CONCURRENT` | `1` | the LLM server can answer more than one question at a time |

Every variable is listed in [REFERENCE.md](REFERENCE.md#3-environment-variables).

> The project's rule: `.env` files are edited by hand, by a person. Tools and scripts do not write them.

## A6. Set up the chat LLM

The chat agent needs an LLM server with an OpenAI-compatible API. The platform uses **Ollama** with the model **`qwen3.5:4b`**, so the model runs on Teagasc hardware and no question or data leaves the organisation.

### Current set-up: Ollama on the same machine as the platform

Until a dedicated LLM server is in place, Ollama runs directly on the machine that runs Docker, and the containers reach it at:

```
LLM_BASE_URL=http://host.docker.internal:11434/v1
LLM_MODEL=qwen3.5:4b
```

These are the values in `.env.dev` and `.env.prod`. `host.docker.internal` is the name containers use for the machine they run on (Docker Desktop provides it; on Linux, compose maps it with `extra_hosts`). `11434` is Ollama's port.

1. Install Ollama (A2). On Windows it starts by itself and shows an icon in the system tray.
2. Set the Ollama server settings as user environment variables. In PowerShell:

   ```powershell
   setx OLLAMA_CONTEXT_LENGTH 8192     # room for the system prompt, tool results and chat history
   setx OLLAMA_KEEP_ALIVE -1           # keep the model in memory between questions
   setx OLLAMA_NUM_PARALLEL 1          # one question at a time, matching AGENT_MAX_CONCURRENT=1
   ```

   Then quit Ollama (tray icon → Quit) and start it again: settings apply only to programs started after `setx`. On Linux, set the same variables in the Ollama systemd service (`systemctl edit ollama`) and restart it.
3. Download the model (about 3 GB, once):

   ```bash
   ollama pull qwen3.5:4b
   ```

4. Check that it answers and how it runs:

   ```bash
   ollama run qwen3.5:4b "Reply with OK."
   ollama ps             # NAME qwen3.5:4b, PROCESSOR (GPU or CPU), CONTEXT 8192, UNTIL Forever
   curl http://localhost:11434/v1/models      # the API the containers use; lists qwen3.5:4b
   ```

Ollama must be running whenever the platform runs. If SolanumAI starts first, it retries every 30 seconds until Ollama answers (log line `Agent warm-up failed, retrying in 30s`).

### Later: a dedicated LLM server or the Ollama container

- **Another machine** (for example a GPU server): install Ollama there, run steps 2–4 on it, and set `LLM_BASE_URL=http://<server>:11434/v1` in `.env.prod`. No code changes.
- **Ollama in Docker**: set `LLM_BASE_URL=http://ollama:11434/v1` and start with the `llm` profile (`$DC --profile llm up -d`, or `just env=$ENV up-llm`). On the first start `ollama-init` downloads `LLM_MODEL` and checks that it answers. On a Linux host with an NVIDIA GPU (driver and NVIDIA Container Toolkit installed), give the container the GPU in `compose.prod.yaml`:

  ```yaml
  services:
    ollama:
      deploy:
        resources:
          reservations:
            devices:
              - driver: nvidia
                count: all
                capabilities: [gpu]
  ```

### Sizing

| LLM host | Expected answer time |
|---|---|
| NVIDIA GPU with 8 GB or more memory | seconds to tens of seconds |
| CPU only | minutes per answer; acceptable for testing, not for daily use |

These are planning figures for a 4B-parameter model; measure on the target machine before go-live. A larger model gives better answers and needs more GPU memory: change `LLM_MODEL` only, no code changes.

## A7. Build the images

```bash
$DC build pipeline-core      # also used by pipeline-webserver and pipeline-daemon
$DC build mlflow
$DC build solanumai          # includes R 4.6 and statgenGxE: the slowest build (~10 min the first time)
```

Short form: `just build` (dev) or `just env=prod build` (prod).

Build the images **one at a time**. Parallel builds share uv's cache and can stop with a lock time-out.

Then start the platform in one of two ways:

| | Start from the handover backup (A8) | Start empty (A9) |
|---|---|---|
| For | **a new Teagasc installation** | a test machine, or a clean rebuild |
| You get at once | all trial data, the trained and served OA model, every MLflow experiment, the Dagster history | an empty platform |
| Then | nothing to run: predict, explore and chat straight away | load the trial files, then train a model |

## A8. Start from the handover backup (recommended)

The handover backup is two files made with `just backup` (C4):

| File | Contains |
|---|---|
| `db_<date>.dump` | the whole database: raw trial data, dbt tables, reference seeds, Dagster run history, MLflow experiments and model registry (`oa_prod@champion`), app tables |
| `mlartifacts_<date>.tgz` | the MLflow artifacts: model files, explainer samples, CV tables and plots |

The restore must run on a **new installation**, before anything else is started, so that nothing writes to the database while it loads. It does not contain passwords: the new installation keeps its own (A4).

1. Complete A1–A7 (tools, code, secrets, settings, LLM, images). Do not run `up` yet.
2. Copy the two backup files into `backups/<env>/` in the repository folder (for prod: `backups/prod/`).
3. Restore, either with one command:

   ```bash
   just env=$ENV restore <date>          # e.g. just env=prod restore 2026-11-30
   ```

   or step by step:

   ```bash
   $DC create                     # containers, volumes and networks; nothing starts
   $DC start postgres             # first start: creates the roles and schemas (init.sql)
   until $DC logs postgres 2>&1 | grep -q "PostgreSQL init process complete"; do sleep 2; done; sleep 5
   $DC exec postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists /backups/db_<date>.dump'
   MSYS_NO_PATHCONV=1 docker run --rm -v potato_mlflow_artifacts_$ENV:/v -v "$PWD/backups/$ENV":/b \
     debian:bookworm-slim sh -c 'cd /v && tar xzf /b/mlartifacts_<date>.tgz'
   $DC up -d
   $DC ps                         # wait until every service is "healthy"
   ```

4. Open SolanumAI (table below). Within a minute the OA model card appears: predictions, the Explorer and the chat work at once. Nothing needs to be loaded or trained.

Notes:

- `just restore` stops with a message if the database volume `potato_pgdata_<env>` already exists, so it can never overwrite a running installation by mistake.
- Owners, grants and default privileges come back exactly as they were, because the role names are the same in every environment. The database name may differ (`potato_dev` → `potato`).
- `MSYS_NO_PATHCONV=1` stops Git Bash from rewriting `/v` and `/b` into Windows paths.
- Keep the backup files in Teagasc's file store, not in Git (`backups/` is git-ignored).

Open:

| URL | What | Sign in |
|---|---|---|
| http://localhost:8000 | SolanumAI | password in `secrets/<env>/app-login-password` |
| http://localhost:3000 | Dagster | none (see the security note in C8) |
| http://localhost:5000 (dev only) | MLflow | none: kept on 127.0.0.1 |
| `localhost:5432` (dev only) | Postgres (for DBeaver, psql) | any role in REFERENCE.md, password in `secrets/dev/<role>-password` |

## A9. Start empty

```bash
$DC up -d                    # just up  /  just env=prod up
$DC ps                       # wait until every service is "healthy"
```

- The first start takes 1–2 minutes: Postgres creates the roles and schemas, MLflow creates its tables, dbt parses the project.
- Postgres creates roles, schemas and grants **only when its data volume is empty** (the first start). See C5 if you change `init.sql` later.
- An empty platform has no data and no model: load the trial files (A10), then train (A11). The SolanumAI home page shows no model card until a model is promoted.

## A10. Load the trial data

1. Copy the trial Excel files (`.xlsx`, `.xls`) into `data/incoming/` (mounted as `/data/incoming` in the pipeline containers).
2. The Dagster sensor `incoming_file_sensor` checks the folder every 30 seconds and starts one `trial_ingest` run per file. The file moves to `data/processing/<run>/` while it loads, then to `data/archive/` when it succeeds, or to `data/failed/` with a `.error.txt` explaining why. Valid rows go to `raw.valids`; rows that fail validation go to `raw.rejects`.
3. The dbt models are *eager*: when the raw data changes, Dagster rebuilds `staging.stg_trials`, then `intermediate.int_trials`, `int_trait_plot_level` and `int_trait_experiment_level`, and runs the dbt tests.
4. The first time, or after changing a seed: in Dagster open **Assets → select all → Materialize selected**.

Reference data (dbt seeds, in schema `reference`):

| Seed | What it holds | When to edit |
|---|---|---|
| `trait_dictionary` | each trait: data type, valid min/max, whether the agent may use it, direction (higher/lower is better) | a new trait, or a new valid range |
| `location_map` | raw location text → clean location and environment (`ne` North Europe, `med` Mediterranean) | a new trial site appears |

A site missing from `location_map` gets no environment and fails the `unexpected_env_type` test, so it does not reach the models silently.

## A11. Train a model

Not needed after a restore (A8): the backup already holds the trained, served model and the model-selection results.

| You want to | Do | Time |
|---|---|---|
| retrain on the current data | Dagster: **Jobs → `train_oa_model` → Materialize** (C3) | minutes to tens of minutes |
| re-run the full model comparison (scientists), or train on an empty platform | the experiments below, then retrain | about an hour |

**The full experiments** run on the host against the `dev` stack. Set the connection once per terminal:

```bash
export DB_HOST=localhost DB_PORT=5432 DB_NAME=potato_dev
export ML_USER=ml_ro ML_PASSWORD_FILE=secrets/dev/ml-password
export MLFLOW_TRACKING_URI=http://localhost:5000
R="uv run --package potato-ml --extra experiments python -m"
```

Run in this order (each logs to MLflow; none of them needs a file change):

```bash
$R potato_ml.experiments.oa.missing_threshold   # 1. how much missing data to allow in training
$R potato_ml.experiments.oa.imputation          # 2. median / mean / flags: which fill-in works
$R potato_ml.experiments.oa.model_selection     # 3. all models with defaults, 5-fold CV by variety: picks the winner
$R potato_ml.experiments.oa.tuning              # 4. nested CV (5 outer x 3 inner, 20 trials): honest tuned score of the winner
$R potato_ml.train --task oa --model auto --tune 40 --register --promote   # 5. production model, served by SolanumAI
$R potato_ml.experiments.oa.xai                 # 6. SHAP importance of the served model (optional)
$R potato_ml.experiments.oa.env_transfer        # 7. does a model trained on one region work in the other? (optional)
```

Short form: `just experiments` (1–4), `just train-prod` (5).

Then restart SolanumAI so it loads the new version: `$DC restart solanumai`.

Notes:

- SVR is switched off in steps 1–3 because it is slow on this data size. To include it, uncomment it in the `COMPARED` list of each script.
- `--model auto` takes the winner of the latest model selection; it stops with a clear message if there is none yet. A baseline is never put in production.
- Step 5 tunes and scores on the same folds, so its CV numbers are slightly optimistic. The unbiased tuned score is the one from step 4.

---

# Part B. Use the apps

## B1. Sign in to SolanumAI

Open http://localhost:8000 (or the server address). Sign in with the shared password, or with **Sign in with Microsoft** when IT has turned it on. A session lasts 8 hours. **Log out** is top right.

The top bar has three sections: **Models**, **Explorer**, **Chat**.

## B2. Models: predict a score

The home page shows one card per model that is loaded. A model that is still loading, or that failed to load, is hidden until it is ready (IT can see why at `/api/models/status`).

**Predict tab, one plot:**

1. Choose the environment (required): Mediterranean or North Europe.
2. Fill in the traits you have. Empty fields are allowed: the model handles missing values and tells you how many were missing.
3. Click **Predict**. You get:
   - the predicted score (OA 0–9),
   - a short explanation and a bar chart of what pushed the score up or down for *this* plot (SHAP),
   - like / dislike buttons. Your feedback is stored with the prediction and helps decide when to retrain.

**Excel batch:**

1. Prepare an `.xlsx` with one row per plot and one column per model input. The page lists the exact column names of the version being served.
2. Upload it (max 20 MB). You download the same file with a prediction column added, named `predictions_oa_v<version>.xlsx`.
3. A missing column stops the upload with its name; an unreadable file gets a clear message.

**Performance tab:** number of predictions, feedback counts, and the last 25 predictions with their inputs, model version and time.

## B3. Explorer: find and export trial data

The explorer shows `intermediate.int_trials`: one row per plot, every trait as a column.

| Filter | How it matches |
|---|---|
| Environment | dropdown: Mediterranean / North Europe |
| Year from / to | inclusive range |
| Location | type to search, or pick from the list |
| Variety | contains the text (case does not matter) |
| Experiment | contains the text |
| Trait | only plots where this trait was recorded |

- 50 rows per page, newest year first.
- The first six columns (year, environment, location, experiment, variety, plot) stay fixed while you scroll sideways.
- **Export CSV** downloads every row that matches the filters, not only the page. It opens directly in Excel (UTF-8 with BOM).

## B4. Chat: ask questions about the trials

Type a question in plain English. The agent decides which tool to use, runs it on the live database and answers with the numbers it found.

Good questions:

- "How many varieties were trialled in the Mediterranean between 2018 and 2024?"
- "Which locations have the most trials?"
- "Rank the top 10 varieties for overall appearance in North Europe since 2015."
- "Rank varieties for dry matter at Oak Park with at least 4 trials."
- "What traits can you rank?"

What happens behind an answer:

| Tool | What it does | Safety |
|---|---|---|
| `describe_data` | which traits, years, sites and varieties exist | read-only |
| `run_sql` | one SQL `SELECT`, checked before it runs | read-only role, SELECT only, allowed schemas only, max 50 rows returned |
| `rank_varieties` | REML/BLUP mixed model in R (statgenGxE): variety rank, standard error, reliability, heritability, warnings | needs ≥ 5 trials and ≥ 10 varieties; stops after 120 s |

Click **intermediate steps** under an answer to see each tool call, its arguments, its time and the start of its result. This is how a scientist checks an answer.

Rankings come with caveats on purpose: low heritability (< 0.3), varieties with few trials, and whether a variety is really distinguishable from the top one.

The sidebar keeps your chats (Today, Yesterday, Previous 7 days, Older). Chats are private to your account: with password sign-in, each user name is its own account; with Microsoft sign-in, each Microsoft account. The bin icon deletes a chat permanently after you confirm.

Speed depends on the LLM host (see A6, Sizing); a ranking adds the R model time, usually a few seconds. The first question after a start can be slower while the model loads.

Limits to know:

- The agent only knows what is in the database. It does not know weather, soil or market data.
- `location` mixes sites and countries (for example `oak park` and `uk`). Ask for a site the way it appears in the location list.
- Variety names are not yet fully standardised (a named form and its breeding code can be two names). A ranking can split one variety's trials across two names.

## B5. Dagster: see and run the pipeline

http://localhost:3000

- **Assets**: the lineage graph, from raw files to dbt tables to `ml/oa/training_data` and `ml/oa/model`. Each asset shows when it last ran, its metadata (row counts, data hash, RMSE, link to the MLflow run) and its checks.
- **Runs**: every run with logs. A failed run can be re-executed from the failed step.
- **Automation**: the ingestion sensor and the weekly training schedule (off by default).
- **Jobs**: `trial_ingest` (one run per incoming file), `train_oa_model`, `promote_oa_model`.

## B6. MLflow: compare runs and manage models

http://localhost:5000

| Experiment | Holds |
|---|---|
| `oa/missing_threshold` | RMSE per threshold and model |
| `oa/imputation` | each fill-in strategy per model |
| `oa/model_selection` | one nested run per model; `summary.csv` and `selected_model.json` on the parent run |
| `oa/tuning` | nested-CV tuned scores |
| `oa/env_transfer` | global vs per-region vs cross-region |
| `oa/production` | every production training: params, CV metrics (overall, per region, per missing band), out-of-fold predictions, training-data snapshot, model |
| `oa/xai` | SHAP importance plots and tables |

**Models → oa_prod**: every registered version, with aliases. SolanumAI serves `@champion`. New versions arrive as `@challenger`.

---

# Part C. Run and maintain

## C1. Everyday commands

With `ENV` and `DC` set as in the conventions at the top:

| Task | Command | `just` (add `env=prod` for prod) |
|---|---|---|
| status | `$DC ps` | `just ps` |
| follow a log | `$DC logs -f solanumai` | `just logs solanumai` |
| restart one service | `$DC restart solanumai` | `just restart solanumai` |
| apply a changed setting or secret | `$DC up -d --force-recreate solanumai` | `just recreate solanumai` |
| stop everything, keep data | `$DC stop` | `just stop` |
| fresh containers, keep data | `$DC down --remove-orphans` then `$DC up -d` | `just fresh` (prod: `just env=prod build` first after a code change) |
| start again | `$DC up -d` | `just up` |

> **Never run `docker compose down -v`.** `-v` deletes the volumes: the database, the MLflow models and the Dagster history. `down` without `-v` is safe.

## C2. Update to a new version of the code

```bash
git pull
$DC build pipeline-core && $DC build mlflow && $DC build solanumai
$DC up -d
```

- In dev, code under `apps/` and `packages/` is mounted into the containers: SolanumAI reloads on save; restart `pipeline-core` to reload Dagster code.
- A change to `uv.lock`, a Dockerfile, `dagster.yaml`, or a renamed package folder always needs a rebuild: the images hold their own copy.

## C3. Retrain and promote a model

Retraining (Dagster): **Jobs → train_oa_model → Launchpad**:

```yaml
ops:
  ml__oa__model:          # the Launchpad fills in the exact key
    config:
      model: auto         # or a model name: ridge, knn, svr, rf, xgb, lgbm
      n_trials: 40        # Optuna trials; 0 = the model's defaults (faster)
      register: true      # register the result as a new version @challenger
```

`model: auto` uses the winner of the latest model-selection run in MLflow; after a restore (A8) that run is already there, so the defaults work as they are.

Before training, three blocking checks on the data must pass: at least 200 plots, at least 50 varieties, both environments present. After training, the check `not_worse_than_champion` warns when the new RMSE is more than 2% worse than the served model.

To run it every week, switch on the schedule `weekly_oa_training` (Sunday 02:00, Europe/Dublin) under **Automation**.

Promotion is **always a person's decision**:

1. Compare the challenger and the champion: the asset metadata in Dagster (RMSE overall and per region, and the check result), or MLflow `oa/production` in dev.
2. Run the job **promote_oa_model** with `version: "<n>"`.
3. Restart SolanumAI: `$DC restart solanumai`.

Roll back: promote the previous version number the same way.

## C4. Back up and restore

What holds data:

| Volume / folder | Contents |
|---|---|
| `potato_pgdata_<env>` | everything in Postgres: trial data, dbt tables, Dagster history, MLflow runs, chats, predictions |
| `potato_mlflow_artifacts_<env>` | model files, plots, CSV artifacts |
| `potato_ollama_models_<env>` | the LLM (can be downloaded again) |
| `./data` | the incoming Excel files |
| `./secrets/<env>` | passwords: back up to the password vault, not with the data |

Back up (writes to `./backups/<env>/`, which Git ignores):

```bash
just env=$ENV backup
# or:
$DC exec postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc -d "$POSTGRES_DB" -f /backups/db_$(date +%F).dump'
MSYS_NO_PATHCONV=1 docker run --rm -v potato_mlflow_artifacts_$ENV:/v:ro -v "$PWD/backups/$ENV":/b \
  debian:bookworm-slim tar czf /b/mlartifacts_$(date +%F).tgz -C /v .
```

Restore:

- **Into a new installation** (a new server, or after losing the volumes): follow A8. This is the clean path and gives no errors.
- **Over an existing installation** (to go back to an earlier state): stop everything that writes, restore, start again:

  ```bash
  $DC stop solanumai pipeline-core pipeline-webserver pipeline-daemon mlflow
  $DC exec postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists /backups/db_<date>.dump'
  MSYS_NO_PATHCONV=1 docker run --rm -v potato_mlflow_artifacts_$ENV:/v -v "$PWD/backups/$ENV":/b \
    debian:bookworm-slim sh -c 'cd /v && tar xzf /b/mlartifacts_<date>.tgz'
  $DC up -d
  ```

  Tables and views created *after* the backup are not removed, and `pg_restore` reports that it could not drop the schema that holds them (`errors ignored on restore: N`). The backed-up objects are still restored. For an exact copy, restore into a new installation instead.

Test a restore on a test machine at least once. A backup that was never restored is not yet a backup.

**Before making the handover backup**, remove test chats and test predictions if they should not be handed over (they are personal or test data):

```bash
$DC exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "TRUNCATE app.chat_messages, app.chat_conversations, app.predictions"'
```

## C5. Change roles or grants

`docker/postgres/init.sql` runs only on an empty database. To apply a change to an existing database, run the changed statements by hand as `postgres`:

```bash
$DC exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'      # just env=$ENV psql
```

Table grants for dbt tables come from `+grants` in `dbt_project.yml` and are applied when dbt rebuilds the tables. dbt also *revokes* grants that are not in the config, so add new readers there, not by hand.

## C6. Rotate a password

1. Write the new value into `secrets/<env>/<name>` (or delete the file and run `make_secrets.py`).
2. For a database role, set it in Postgres too: `ALTER ROLE <role> PASSWORD '<new>';` (psql as `postgres`).
3. Recreate the services that use it: `$DC up -d --force-recreate <services>`. REFERENCE.md lists which services get which secret.

## C7. Turn on Microsoft sign-in

1. In Microsoft Entra ID, register an app. Redirect URI: `https://<server>/auth/microsoft/callback`.
2. In `.env.prod`: `MS_CLIENT_ID=<application id>`, `MS_TENANT=<tenant id>`. `common` and `organizations` are refused on purpose.
3. Put the client secret in `secrets/prod/ms-client-secret` and add it to the `solanumai` secrets in compose *(not wired yet: see ROADMAP "before production")*.
4. For personal Microsoft accounts, `MS_TENANT=consumers` **requires** `ALLOWED_EMAILS=a@x.com,b@y.com`: without it, anyone with a Microsoft account could sign in, so the app refuses to start.

## C8. Production checklist

- `.env.prod` + `compose.prod.yaml`; `APP_ENV=prod` turns off the API docs pages (`/docs`).
- HTTPS in front of SolanumAI (reverse proxy or Azure front door), then `COOKIE_SECURE=true`.
- Bind every port except SolanumAI's to `127.0.0.1` or the internal network only. **Dagster and MLflow have no login.** In `compose.dev.yaml`, Dagster (3000) and Postgres (5432) are bound to `127.0.0.1`, as in `compose.prod.yaml`.
- New secrets made on the server; old ones never reused.
- Only the ML team registers models: a model file is a pickle and runs code when loaded.
- Chats are personal data: agree a retention period (GDPR) and schedule the clean-up (`ChatStore.delete_older_than(days)` exists; the schedule does not yet).
- Nightly backup (C4) copied off the machine.

---

# Part D. Fix common problems

| Symptom | Cause | Fix |
|---|---|---|
| `secret ... is not a file` or a secret is a folder | Docker started before the file existed | run `make_secrets.py` twice (A4) |
| `password authentication failed for user "ml_ro"` | volume created before the role was added; init did not re-run | create the role by hand (C5), or reset a dev database |
| `permission denied for table int_trials` | dbt grants not applied yet | rebuild the dbt assets in Dagster |
| `ModuleNotFoundError: potato_ml` on the host | the root is a virtual workspace | use `uv run --package potato-ml ...` |
| `No module named lightgbm` | experiments extra missing | add `--extra experiments` |
| Build stops: `Timeout ... lock` on the uv cache | parallel builds | build images one at a time (A7) |
| Container still uses an old package path after a folder rename | editable installs store the path | rebuild the images |
| `dagster.yaml` change ignored | the file is copied into the image | rebuild `pipeline-core` |
| SolanumAI home page shows no model | no `@champion` yet, wrong `MODEL_NAME_OA`, or form and model inputs differ | open `/api/models/status`; restore the handover backup (A8), or train and promote (A11); restart |
| `form/model mismatch` in the log | the served model's inputs differ from the form in `schemas.py` | make `schemas.py` match `tasks.py`, or train a model with the form's inputs |
| Chat: "can't answer right now" | Ollama not running or not reachable | `ollama ps` on the host; check `LLM_BASE_URL`; `$DC logs solanumai` |
| Chat is very slow | LLM running on CPU, or the model is reloaded for every question | `ollama ps`: check the processor and that keep-alive is Forever; see A6, Sizing |
| "Agent warm-up skipped" in the log | Ollama started after SolanumAI | harmless: it retries every 30 s |
| `rank_varieties` fails to find R | wrong Rscript path | the image sets `RSCRIPT_PATH=/usr/local/bin/Rscript`; rebuild SolanumAI |
| The page looks broken after an update | the browser cached old JS/CSS | Ctrl+F5 |
| `INFO: Will watch for changes` in the SolanumAI log | dev mode auto-reload | expected in dev; prod runs without `--reload` |
