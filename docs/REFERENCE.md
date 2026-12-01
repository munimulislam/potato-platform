# Reference

Every container, setting, endpoint, asset and command. For the "why", see [DESIGN.md](DESIGN.md). For step-by-step use, see [MANUAL.md](MANUAL.md).


---

## 1. Containers

Start: `docker compose --env-file .env.<env> -f compose.yaml -f compose.<env>.yaml up -d [--profile llm]`

| Service | Image | Command | Port (dev) | Networks | Secrets | Volumes | Health |
|---|---|---|---|---|---|---|---|
| `postgres` | `postgres:17-bookworm` | default | `127.0.0.1:5432:5432` | backend | all 9 DB passwords | `pgdata`, `init.sh`, `init.sql`, `./backups/<env>:/backups` | `pg_isready` |
| `pipeline-core` | `${REGISTRY}/pipeline:${IMAGE_TAG}` built from `docker/pipeline.Dockerfile`, target `${APP_ENV}` | `dbt deps && dbt parse && dagster code-server start -h 0.0.0.0 -p 4000 -m potato_pipeline.definitions --location-name potato_pipeline` | none (gRPC 4000 internal) | backend, egress | dlt, dbt, dagster, agent, ml | `./data:/data`, `dagster_storage`; dev: source mounts | `dagster api grpc-health-check -p 4000` |
| `pipeline-webserver` | same as core | `dagster-webserver -h 0.0.0.0 -p 3000 -w .../workspace.yaml` | `127.0.0.1:3000:3000` | backend, egress | dagster | | `GET /server_info` |
| `pipeline-daemon` | same as core | `dagster-daemon run -w .../workspace.yaml` | none | backend, egress | dagster | | |
| `mlflow` | `${REGISTRY}/mlflow:${MLFLOW_VERSION}` from `docker/mlflow.Dockerfile` | `mlflow server --host 0.0.0.0 --port 5000 --workers 2 --backend-store-uri postgresql+psycopg2://... --artifacts-destination /mlartifacts --allowed-hosts ...` | `127.0.0.1:5000` | backend | mlflow | `mlflow_artifacts:/mlartifacts` | `GET /health` |
| `solanumai` | `${REGISTRY}/solanumai:${IMAGE_TAG}` from `docker/solanumai.Dockerfile` | `uvicorn solanumai.main:app --host 0.0.0.0 --port 8000 --workers 1` (dev: `--reload`) | `127.0.0.1:8000` | backend, egress | session-secret, app-login-password, agent, app, app-owner | dev: source mounts | `GET /health` |
| `ollama` (profile `llm`) | `ollama/ollama:${OLLAMA_VERSION}` | default | dev: `127.0.0.1:11435:11434` | backend, egress | | `ollama_models` | `ollama list` |
| `ollama-init` (profile `llm`) | same | `ollama pull $LLM_MODEL && ollama run $LLM_MODEL 'Reply with OK.'` then exits | | backend | | | must exit 0 |

Start order: `postgres` healthy → `pipeline-core` healthy → webserver, daemon. `mlflow` after `postgres`. `solanumai` after `postgres` healthy, `mlflow` started, and `ollama-init` done (only when the `llm` profile is on).

### Images

| Dockerfile | Base | Stages | Contents |
|---|---|---|---|
| `pipeline.Dockerfile` | `python:3.12.10-slim-bookworm` + uv 0.13.7 | `base` → `source` → `dev` / `prod` | `uv sync --frozen --package potato_pipeline`; `dagster.yaml` and `workspace.yaml` copied to `DAGSTER_HOME`; entrypoint `with-secrets` |
| `solanumai.Dockerfile` | `python:3.12.10-slim-bookworm` + uv 0.13.7 | `base` → `source` → `dev` / `prod` (user `solanumai`, uid 1000) | R 4.6.0 from the Posit `.deb` (Debian 12), packages statgenGxE, statgenSTA, lme4, jsonlite from Posit Package Manager binaries; `uv sync --frozen --package solanumai`; `RSCRIPT_PATH=/usr/local/bin/Rscript` |
| `mlflow.Dockerfile` | `python:3.12.10-slim-bookworm` | single | `mlflow==${MLFLOW_VERSION}`, `psycopg2-binary`; entrypoint `with-secrets` |

Build arguments: `PYTHON_VERSION=3.12.10`, `DEBIAN_RELEASE=bookworm`, `UV_VERSION=0.13.7`, `R_VERSION=4.6.0`, `R_OS=debian-12` (SolanumAI), `MLFLOW_VERSION` (MLflow).

Fixed image environment (pipeline): `DAGSTER_HOME=/opt/dagster/dagster_home`, `DLT_HOME=/opt/dagster/dlt`, `DBT_PROJECT_DIR=DBT_PROFILES_DIR=/app/apps/dbt/transformation`, `PIPELINE_DATA_DIR=/data`, `SECRETS_DIR=/run/secrets`, `PATH=/app/.venv/bin:$PATH`, `UV_PYTHON_DOWNLOADS=never`.

### Volumes and networks

| Name | Mounted in | Holds |
|---|---|---|
| `potato_pgdata_<env>` | postgres | the whole database |
| `potato_dagster_storage_<env>` | pipeline-core | Dagster local compute logs and files |
| `potato_mlflow_artifacts_<env>` | mlflow | model files and run artifacts |
| `potato_ollama_models_<env>` | ollama | downloaded LLMs |
| network `potato_backend_<env>` | all | internal traffic |
| network `potato_egress_<env>` | pipeline, solanumai, ollama | internet access |

### Secrets

Files in `secrets/<env>/`, created by `scripts/make_secrets.py`, mounted at `/run/secrets/<name>`. `with-secrets` exports each as an environment variable before the main command starts: the file name without `.txt`, `-` replaced by `_`, upper case (`agent-password` → `AGENT_PASSWORD`). A variable that is already set is left alone. It ends with `exec "$@"`.

| Secret | postgres | pipeline-core | webserver / daemon | mlflow | solanumai |
|---|:-:|:-:|:-:|:-:|:-:|
| `postgres-password` | ✓ | | | | |
| `dlt-password` | ✓ | ✓ | | | |
| `dbt-password` | ✓ | ✓ | | | |
| `dagster-password` | ✓ | ✓ | ✓ | | |
| `agent-password` | ✓ | ✓ | | | ✓ |
| `app-password` | ✓ | | | | ✓ |
| `app-owner-password` | ✓ | | | | ✓ |
| `mlflow-password` | ✓ | | | ✓ | |
| `ml-password` | ✓ | ✓ | | | |
| `session-secret` | | | | | ✓ |
| `app-login-password` | | | | | ✓ |
| `ms-client-secret` | | | | | needed for Microsoft sign-in; **not wired in compose yet** |

---

## 2. Database

One database (`potato_dev` / `potato`). Schemas and owners are created by `docker/postgres/init.sql` on the first start.

| Schema | Owner | Contents | Readers |
|---|---|---|---|
| `raw` | dlt | `valids` (rows that passed validation), `rejects` (rows that failed), dlt load tables | dbt |
| `raw_staging` | dlt | dlt staging (merge) tables | |
| `staging` | dbt | `stg_trials` | agent_ro, app, ml_ro |
| `intermediate` | dbt | `int_trials`, `int_trait_plot_level`, `int_trait_experiment_level` | agent_ro, app, ml_ro |
| `marts` | dbt | reserved (`fct_variety_trial_relative_performance` is documented, not yet built) | agent_ro, app, ml_ro |
| `reference` | dbt | seeds `trait_dictionary`, `location_map` | agent_ro, app, ml_ro |
| `dagster` | dg | Dagster runs, events, schedules | |
| `mlflow` | mlflow | MLflow tracking and registry | |
| `app` | app_owner | `predictions`, `chat_conversations`, `chat_messages` | app (read/write rows) |

Role settings: `agent_ro` and `ml_ro` have `default_transaction_read_only = on`; `dg` and `mlflow` have their own `search_path`. `CONNECT` is revoked from `PUBLIC`; `CREATE` on `public` is revoked.

Table grants on dbt models come from `dbt_project.yml` (`+grants: select: [agent_ro, app, ml_ro]` on seeds, staging and intermediate). dbt revokes grants that are not in this list.

### Key columns

`intermediate.int_trials`: `variety`, `experiment_name`, `location`, `env_type` (`ne` | `med`), `plot`, `year`, then one column per trait (same names as the source files, lower case), plus `yield` (= `finalyield`, else `yield_total_t_ha`).

`intermediate.int_trait_experiment_level`: `variety`, `experiment_name`, `trait`, `year`, `env_type`, `location`, `value` (mean of the variety's plots), `n_plots`.

`app.predictions`: id, model key, model version, user, inputs (JSON), value, number missing, feedback, created_at. `app.chat_conversations`: id, user, user name, title, created_at, updated_at. `app.chat_messages`: id, conversation, seq, role, content, payload (displays, table, trace), created_at.

---

## 3. Environment variables

Set in `.env.dev` / `.env.prod` unless marked *secret* (then it comes from a secret file) or *image* (fixed in the Dockerfile). Pydantic settings read names case-insensitively.

### 3.1 Compose and images

| Variable | dev value | Meaning |
|---|---|---|
| `APP_ENV` | `dev` | `dev` or `prod`; picks the env file, the build target, volume and network names, and `secrets/<env>` |
| `COMPOSE_PROJECT_NAME` | `potato-dev` | separates dev and prod stacks on one host |
| `COMPOSE_PROFILES` | (prod: `localdb`) | default compose profiles; add `llm` for the Ollama container |
| `REGISTRY` | `potato` | image name prefix; for Azure: `<name>.azurecr.io` |
| `IMAGE_TAG` | `dev` | image tag (prod: release number) |
| `MLFLOW_VERSION` | `3.18.0` | MLflow server version; must equal the `mlflow`/`mlflow-skinny` version in `uv.lock` |
| `OLLAMA_VERSION` | `0.40.18` | Ollama image tag |
| `LLM_CONTEXT_LENGTH` | `8192` | Ollama container context window (`OLLAMA_CONTEXT_LENGTH`) |

### 3.2 Database

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `DB_HOST` | `postgres` | all | database host (`localhost` from the host) |
| `DB_PORT` | `5432` | all | port inside Docker; from the host in dev also `5432` (published on 127.0.0.1) |
| `DB_NAME` | `potato_dev` | all | database name; also `POSTGRES_DB` |
| `DB_SSLMODE` | `prefer` | solanumai, mlflow | Postgres SSL mode (`require` on Azure) |
| `POSTGRES_USER` | `postgres` | postgres | superuser name |
| `DLT_USER` / `DBT_USER` / `DAGSTER_USER` | `dlt` / `dbt` / `dg` | pipeline, init | role names |
| `AGENT_USER` | `agent_ro` | solanumai, init | read-only role for the chat agent |
| `APP_USER` / `APP_OWNER_USER` | `app` / `app_owner` | solanumai, init | app runtime role / app schema owner |
| `MLFLOW_USER` | `mlflow` | mlflow, init | MLflow backend role |
| `ML_USER` | `ml_ro` | pipeline, host ML, init | read-only training role |
| `*_PASSWORD` | *secret* | | one per role (`POSTGRES_PASSWORD_FILE` for postgres) |
| `ML_PASSWORD_FILE` | | host ML | path to the ML password file when `ML_PASSWORD` is not set |

### 3.3 MLflow and models

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | pipeline, solanumai, host ML | MLflow server (`http://localhost:5000` from the host) |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES` | `2` | MLflow clients | retries per request |
| `MLFLOW_HTTP_REQUEST_TIMEOUT` | `30` | MLflow clients | seconds per request |
| `MLFLOW_UI_URL` | `http://localhost:5000` | pipeline | link base for MLflow runs shown in Dagster |
| `MODEL_ALIAS` | `champion` | solanumai | registry alias SolanumAI serves |
| `MODEL_NAME_<KEY>` | not set | solanumai | override the registered model name from `registry.py` for model key `<KEY>`, e.g. `MODEL_NAME_OA`; leave unset in normal use |
| `MODEL_RETRY_SECONDS` | `60` | solanumai | wait between model load attempts |

### 3.4 SolanumAI

| Variable | Default | Meaning |
|---|---|---|
| `APP_NAME` | `SolanumAI` | name in the page header |
| `SESSION_SECRET` | *secret* | signs the session cookie |
| `SESSION_MAX_AGE_SECONDS` | `28800` (8 h) | session length |
| `COOKIE_SECURE` | `false` | `true` behind HTTPS |
| `AUTH_PASSWORD_ENABLED` | `true` | shared-password sign-in on/off |
| `APP_LOGIN_PASSWORD` | *secret* | the shared password |
| `MS_CLIENT_ID` | empty | Entra ID application id; non-empty turns Microsoft sign-in on |
| `MS_CLIENT_SECRET` | *secret* | Entra ID client secret |
| `MS_TENANT` | empty | tenant id, or `consumers` (needs `ALLOWED_EMAILS`); `common`/`organizations` are refused |
| `ALLOWED_EMAILS` | empty | comma-separated allow-list |
| `MAX_UPLOAD_MB` | `20` | Excel batch upload limit |

Start-up refuses to run if: no sign-in method is on; password mode has no password; Microsoft mode lacks tenant or secret; tenant is `common`/`organizations`; tenant is `consumers` without `ALLOWED_EMAILS`.

### 3.5 Chat agent and LLM

| Variable | Default | Meaning |
|---|---|---|
| `LLM_MODEL` | `qwen3.5:4b` | model name at the LLM server |
| `LLM_BASE_URL` | `http://host.docker.internal:11434/v1` | OpenAI-compatible endpoint (`http://ollama:11434/v1` for the container) |
| `LLM_API_KEY` | any non-empty value | required by the client; Ollama ignores it |
| `LLM_TEMPERATURE` | `0.0` | sampling temperature |
| `LLM_TIMEOUT_SECONDS` | `600` | per LLM call |
| `LLM_MAX_RETRIES` | `0` | client retries |
| `LLM_NO_THINK` | `false` | `true` asks thinking models to skip the reasoning phase (faster, less careful) |
| `RSCRIPT_PATH` | image: `/usr/local/bin/Rscript` | R used by `rank_varieties` |
| `AGENT_MAX_CONCURRENT` | `1` (code default `2`) | questions answered at the same time |
| `AGENT_WARM_UP` | `true` | warm the LLM at start-up |
| `AGENT_WARM_UP_RETRY_SECONDS` | `30` | wait between warm-up attempts |

Fixed in code (`AgentConfig`): `max_rounds = 6` tool rounds, `max_rows = 50` rows back to the LLM, allowed schemas `intermediate`, `marts`, `reference`. In `rank_varieties`: R time-out 120 s, at least 5 trials and 10 varieties to fit, heritability warning below 0.3.

Ollama server settings when Ollama runs on the host (MANUAL A6, option B): `OLLAMA_CONTEXT_LENGTH=8192`, `OLLAMA_KEEP_ALIVE=-1`, `OLLAMA_NUM_PARALLEL=1`.

---

## 4. HTTP API (SolanumAI)

All routes need a signed-in session except `/health`, `/static/*` and the sign-in routes. In dev, the OpenAPI pages are at `/docs` and `/openapi.json`; they are off in prod.

### Pages

| Method | Path | Returns |
|---|---|---|
| GET | `/` | model cards |
| GET | `/model/{model_key}?tab=predict\|performance` | model page |
| GET | `/explorer` | explorer page |
| GET | `/chat` | chat page |
| GET | `/logout` | ends the session |
| GET, POST | `/login` | sign-in page; password sign-in (form fields `username`, `password`) |
| GET | `/auth/microsoft`, `/auth/microsoft/callback` | Microsoft sign-in and its redirect URI |

### Predictions

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/model/{model_key}/predict` | form fields of the model's input schema (`env_type` required) | HTML fragment: score, missing count, SHAP text and bars, prediction id; or field errors |
| POST | `/model/{model_key}/predict-excel` | multipart `file` (.xlsx, ≤ `MAX_UPLOAD_MB`) | `.xlsx` with predictions; 400 unreadable file or missing columns; 413 too large |
| POST | `/feedback/{pred_id}/{value}` | `value` = `like` \| `dislike` | HTML confirmation; 404 unknown prediction |
| GET | `/api/models/status` | | `[{key, loaded, version, error}]` |
| GET | `/health` | | `{"status": "ok"}` |

OA input fields: `env_type` (`MED` \| `NE`, lower-cased before prediction), and optional numbers `tubersize`, `eveness`, `appearance`, `tubnumbers`, `eyedepth`, `uniformity`, `ffscab`, `ffdefects`, `ffhollowh`, `ff_irs` (0–9 for scores). The form must match the served model's feature list; see the note on `yield` in ROADMAP.

### Explorer

| Method | Path | Query parameters | Returns |
|---|---|---|---|
| GET | `/api/explorer` | `env_type`, `year_from`, `year_to`, `location`, `variety`, `experiment`, `trait`, `page` (from 1), `format` = `json` \| `csv` | JSON page `{columns, rows, page, page_size: 50, has_next, options}` or a CSV of all matching rows |

Unknown parameters are rejected (422); blank values mean "no filter"; `year_from` must not be after `year_to`. Text filters match "contains", case-insensitive. Options: environments, locations, min and max year, traits.

### Chat

| Method | Path | Body / params | Returns |
|---|---|---|---|
| POST | `/api/chat` | `{"conversation_id": uuid \| null, "message": "1–4000 chars"}` | `{conversation_id, message: {id, role, content, displays, table, trace, created_at}}` |
| GET | `/api/chat/conversations` | | your 50 latest conversations `[{id, title, created_at, updated_at}]` |
| GET | `/api/chat/conversations/{id}` | | conversation with all messages; 404 if not yours |
| DELETE | `/api/chat/conversations/{id}` | | 204; 404 if not yours |

A new conversation takes its title from the first line of the first message (80 characters). The last 40 messages are sent to the LLM as history. `trace` lists each tool call (`tool`, `arguments`, `seconds`, first 500 characters of `result`) and the round count. When the LLM or database is down the answer is a plain message, not an error page; the question is still saved.

---

## 5. Dagster definitions

Code location `potato_pipeline` (`-m potato_pipeline.definitions`, `load_from_defs_folder`).

| Kind | Name | Details |
|---|---|---|
| asset | `trial_raw_data` (ingestion) | dlt load of incoming Excel files into `raw` |
| job | `trial_ingest` | runs the ingestion asset for one file |
| sensor | `incoming_file_sensor` | every 30 s: one run per `.xlsx`/`.xls` in `/data/incoming` (oldest first); running by default. Files move to `processing/<run>/`, then `archive/` or `failed/` (with `.error.txt`) |
| assets | dbt models and seeds | `dbt build`; groups `dbt_staging`, `dbt_intermediate`, `dbt_reference`; automation: eager |
| asset | `ml/oa/training_data` | eager after `int_trials`; metadata: `n_rows`, `n_varieties`, `year_min`, `year_max`, `data_hash`, `environments` |
| checks | `enough_rows` (≥ 200), `enough_varieties` (≥ 50), `two_environments` | blocking |
| asset | `ml/oa/model` | config `TrainConfig`: `model` (`auto`: winner of the latest model selection), `n_trials` (40), `register` (true); metadata: `rmse`, `rmse_se`, `rmse_ne`, `rmse_med`, `model`, `spearman_variety`, `registered_version`, `mlflow_run` link |
| check | `not_worse_than_champion` | WARN if RMSE > champion × 1.02 |
| job | `train_oa_model` | `ml/oa/training_data` + `ml/oa/model`, tag `cpu_heavy` |
| schedule | `weekly_oa_training` | `0 2 * * 0` Europe/Dublin, stopped by default |
| job | `promote_oa_model` | config `PromoteConfig`: `version` (string) |
| resources | `dbt`, `dlt` | `DbtCliResource(DBT_PROJECT_DIR)`, `DagsterDltResource` |

Instance (`apps/pipeline/dg_home/dagster.yaml`, copied into the image): Postgres storage from env; `max_concurrent_runs: 2`; tag limits `postgres=trial: 1`, `cpu_heavy: 1`; run monitoring on.

---

## 6. Command-line reference

### 6.1 `scripts/make_secrets.py`

```
uv run python scripts/make_secrets.py [dev|prod]      # default: dev
```

Creates every missing secret in `secrets/<env>/` (48 random bytes, URL-safe). Keeps existing files. Removes a folder with a secret's name (left by Docker); run again to create the file.

### 6.2 `potato_ml.train` (production training)

```
uv run --package potato-ml python -m potato_ml.train [--task oa] [--model auto|NAME] [--tune N] [--register [--promote]]
```

| Argument | Default | Meaning |
|---|---|---|
| `--task` | `oa` | task name from `TASKS` |
| `--model` | `auto` | `auto` = winner of the latest finished `oa/model_selection` run; or `ridge`, `knn`, `svr`, `rf`, `xgb`, `lgbm` |
| `--tune N` | `0` | Optuna trials before the final fit (0 = model defaults) |
| `--register` | off | register as a new version of `oa_prod` with alias `@challenger` |
| `--promote` | off | also move `@champion` to it; needs `--register` |

Prints model, RMSE ± SE, variety Spearman and the MLflow run id. MLflow experiment `oa/production`, run name `<model>_prod`.

Environment needed on the host: `DB_HOST`, `DB_PORT`, `DB_NAME`, `ML_USER`, `ML_PASSWORD` or `ML_PASSWORD_FILE`, `MLFLOW_TRACKING_URI`.

### 6.3 OA experiments (`potato_ml.experiments.oa.*`)

```
uv run --package potato-ml --extra experiments python -m potato_ml.experiments.oa.<name> [args]
```

| Module | Arguments | MLflow experiment | What it does |
|---|---|---|---|
| `missing_threshold` | none | `oa/missing_threshold` | thresholds 0.1–1.0 of missing numeric traits allowed in training, for ridge, rf, knn, xgb, lgbm (svr off); best = lowest mean RMSE |
| `imputation` | none | `oa/imputation` | median/mean, with and without missing flags, for ridge, rf, xgb (svr off) |
| `model_selection` | none | `oa/model_selection` | every model with defaults, 5-fold GroupKFold; writes `summary.csv`, `selected_model.json` |
| `tuning` | `--model auto\|NAME` (default `auto`) | `oa/tuning` | nested CV: outer 5, inner 3, 20 trials per fold |
| `env_transfer` | none | `oa/env_transfer` | A global model, B per-environment models, C train on one environment, test on the other |
| `xai` | none | `oa/xai` | SHAP of `oa_prod@champion`; one-hot columns summed back; mean abs SHAP overall and per environment |

### 6.4 Agent CLI

An interactive terminal chat with the same agent and tools, for testing prompts without the web app. No arguments; settings come from the environment:

```bash
DB_HOST=localhost DB_PORT=5432 DB_NAME=potato_dev \
AGENT_USER=agent_ro AGENT_PASSWORD_FILE=secrets/dev/agent-password \
LLM_MODEL=qwen3.5:4b LLM_BASE_URL=http://localhost:11434/v1 LLM_API_KEY=ollama \
uv run --package potato-data-agent potato-data-agent
```

Commands inside: `/trace` (tool calls of the last answer), `/reset` (forget the conversation), `/exit`.

### 6.5 dbt and Dagster inside the container

```bash
DC="docker compose --env-file .env.dev -f compose.yaml -f compose.dev.yaml"
$DC exec -w /app/apps/dbt/transformation pipeline-core with-secrets dbt build          # models + tests
$DC exec -w /app/apps/dbt/transformation pipeline-core with-secrets dbt seed           # reload seeds
$DC exec -w /app/apps/dbt/transformation pipeline-core with-secrets dbt test --select int_trials
```

`with-secrets` is needed with `exec` because `exec` skips the image entrypoint that turns secret files into variables (the script ends with `exec "$@"`). In normal use, run dbt from the Dagster UI instead.

### 6.6 just recipes

`just --list` shows them all. Variable `env` (default `dev`): `just env=prod up`.

| Recipe | Does |
|---|---|
| `secrets` | create missing secret files |
| `build` | build pipeline, mlflow, solanumai images one at a time |
| `up` / `up-llm` | start (with the Ollama container) |
| `stop`, `ps`, `logs SERVICE`, `restart SERVICE`, `recreate SERVICE` | everyday control |
| `down` | remove containers and network; keeps all data volumes |
| `fresh` | `down` then `up`: fresh containers, same data |
| `dbt ARGS` | run dbt in the pipeline container |
| `psql` | Postgres shell as `postgres` |
| `experiments` | the four OA experiments in order |
| `train-prod [trials]` | tune (default 40 trials), train, register and promote the production OA model, then restart SolanumAI |
| `xai` | SHAP importance of the served model |
| `backup` | database dump + MLflow artifacts into `backups/<env>/` |
| `restore DATE` | restore `db_DATE.dump` and `mlartifacts_DATE.tgz` from `backups/<env>/` into a new installation; refuses if the database volume exists |
| `test`, `lint` | pytest, ruff |

---

## 7. Python packages

| Package (import name) | Location | Used by | Main modules |
|---|---|---|---|
| `potato-core` (`potato_core`) | `packages/potato_core` | pipeline, solanumai | shared helpers |
| `potato_data_agent` | `packages/potato_data_agent` | solanumai | `config.AgentConfig`, `llm.OpenAILLM`, `loop` (agent loop, `warm_up`), `context.ToolContext`, `sql.SqlRunner` (sqlglot checks), `tools/` (`run_sql`, `describe_data`, `rank_varieties`), `r/fit_blup.R`, `prompts/system.md`, `prompts/sql_examples.md`, `schema_card` |
| `potato-ml` (`potato_ml`) | `packages/potato_ml` | pipeline, host experiments | `tasks` (`Task`, `OA`, `TASKS`), `data` (`load`, `TaskData`, `connect`), `features` (`preprocessor`), `models` (`ModelDef`, `MODELS`, `build`), `evaluate` (`group_folds`, `cross_validate`, `metrics`, `summary`), `tuning` (`tune`), `tracking` (MLflow helpers, `selected_model`), `train` (`resolve_model`, `train`, `promote`, `alias_metric`, CLI) |
| `potato_pipeline` | `apps/pipeline` | pipeline containers | `defs/ingestion`, `defs/transform`, `defs/ml`, `defs/resources.py` |
| `solanumai` | `apps/solanumai` | solanumai container | `main`, `settings`, `auth`, `db`, `store`, `model_catalog`, `prediction`, `explain`, `registry`, `schemas`, `contracts`, `agent_runner`, `routes/` |

Package names follow PEP 503: `potato-ml`, `potato_ml` and `Potato.ML` are the same name to uv. The import name is always `potato_ml`.

### Models in `potato_ml.models.MODELS`

| Key | Estimator | Preprocessing | Tunable |
|---|---|---|---|
| `baseline_mean` | `DummyRegressor(mean)` | native NaN | no |
| `baseline_env_mean` | `LinearRegression` on environment only | native NaN, no numeric | no |
| `ridge` | `Ridge` | scaled + imputed | `alpha` |
| `knn` | `KNeighborsRegressor` | scaled + imputed | neighbours, weights |
| `svr` | `SVR(rbf)` | scaled + imputed | `C`, `epsilon`, `gamma` |
| `rf` | `RandomForestRegressor(500)` | imputed | yes |
| `xgb` | `XGBRegressor(hist)` | native NaN | depth, rate, sampling, regularisation |
| `lgbm` | `LGBMRegressor` | native NaN | yes |

### MLflow artifacts of a production run

```
model/                       the sklearn pipeline (pre + est), cloudpickle
model_schema.json            task, target, features (numeric, categorical, order), training-data fingerprint, model, params, CV
explainer/sample.csv         background sample for SHAP (read by SolanumAI)
cv/oof_predictions.csv       out-of-fold predictions with keys
cv/fold_metrics_by_env.csv   per-fold, per-environment metrics
tuning/best_params.json      when tuned
tuning/trials.csv            when tuned
data/training_data.parquet   exact training data
```

### Agent tools

| Tool | Arguments |
|---|---|
| `run_sql` | `sql`: one PostgreSQL SELECT |
| `describe_data` | `trait`, `variety` (contains), `locations` (list), `env_type` (`ne`\|`med`), `year_min`, `year_max`; all optional |
| `rank_varieties` | `trait` (required), `env_type`, `locations`, `year_min`, `year_max`, `min_trials` (default 3), `top_n` (default 10, max 100) |

`rank_varieties` returns per variety: rank, predicted value (BLUP), SE, reliability, number of trials, raw mean, first/last year, whether it is distinguishable from rank 1, trials better than the trial average; and for the model: formula, variance components, heritability, mean reliability, counts, trials excluded as not connected, convergence, run time, package versions, warnings.
