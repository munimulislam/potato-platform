# Design

How the platform is built, why, and what to revisit as it grows.

## 1. Goals and constraints

**What it must do**

1. Load Teagasc trial Excel files without manual copy-paste, and keep bad rows out of the analysis.
2. Keep one clean, tested, plot-level table of all trials (about 1,300 varieties, 31 sites, 2006–2025, about 50 traits).
3. Train, compare, track and serve prediction models (OA now, yield next), with explanations.
4. Let breeders explore data, predict, and ask questions without SQL or R.
5. Rank varieties with an accepted statistical method (REML/BLUP), not only with averages.

**Constraints**

| Constraint | Consequence in the design |
|---|---|
| Trial data must stay on Teagasc machines; no cloud LLM | local LLM (Ollama), all services in Docker on one host |
| One developer, short timeline | few moving parts: one database, one orchestrator, one web app; libraries instead of extra services |
| Modest hardware at first, possibly without a GPU | small LLM (4B) by default, one question at a time; the model is a setting, so a larger one can be used on a GPU server |
| Future move to Azure | everything is a container with settings from env and secret files; nothing depends on a particular machine |
| Results must be defensible to scientists | grouped CV, baselines, nested CV for tuning, statgenGxE for ranking, every run tracked |

## 2. Architecture

```
                       ┌──────────────────────────── Docker host (workstation or server) ─────────────────────────────┐
                       │                                                                                          │
  Excel files          │   pipeline-core (Dagster code server, gRPC 4000)                                         │
  ./data/... ─────────────►  ├─ ingestion: sensor → dlt → raw.valids / quarantine                                │
                       │     ├─ transform: dbt build (eager) → staging → intermediate (+ tests)                   │
                       │     └─ ml: training_data (checks) → model (CV, tune, register @challenger)               │
                       │          ▲                         │                                                    │
                       │   pipeline-webserver :3000          │ MLflow client                                      │
                       │   pipeline-daemon (sensors, schedules, run queue)                                        │
                       │                                     ▼                                                    │
                       │   ┌───────────────── postgres:17 (one database) ─────────────────┐   mlflow :5000       │
                       │   │ raw · raw_staging · staging · intermediate · marts ·          │◄──(runs, registry)  │
                       │   │ reference · dagster · mlflow · app                            │   artifacts volume   │
                       │   └───────────────────────────────────────────────────────────────┘        ▲            │
                       │             ▲ read-only (agent_ro)      ▲ app / app_owner                  │ models     │
                       │             │                           │                                  │            │
                       │   solanumai :8000 (FastAPI + HTMX, uvicorn) ───────────────────────────────┘            │
                       │     ├─ Models: form + Excel batch predictions, SHAP, feedback, monitoring               │
                       │     ├─ Explorer: filtered int_trials, CSV export                                         │
                       │     └─ Chat: potato_data_agent (in-process) ──► Rscript (statgenGxE)                    │
                       │                         │                                                               │
                       └─────────────────────────┼───────────────────────────────────────────────────────────────┘
                                                 ▼ OpenAI-compatible API
                                   Ollama ("ollama" container, or installed on the host)
```

Containers: `postgres`, `pipeline-core`, `pipeline-webserver`, `pipeline-daemon`, `mlflow`, `solanumai`, and optionally `ollama` + `ollama-init` (profile `llm`). Details in [REFERENCE.md](REFERENCE.md#1-containers).

Networks: `backend` (all services, internal) and `egress` (only services that need the internet: pipeline, SolanumAI for Microsoft sign-in, Ollama for model downloads).

## 3. Data flow

```
Excel ──dlt──► raw.valids ──dbt──► staging.stg_trials ──► intermediate.int_trials ──► int_trait_plot_level ──► int_trait_experiment_level
                 │                  (wide, one row/plot)    (wide, no load columns)    (long: plot × trait)      (variety × experiment × trait,
                 └─► quarantine     clean names, locations,                                                       replicate plots averaged)
                                    env_type, range checks,
                                    yield merged
```

| Model | Grain | Built by | Used by |
|---|---|---|---|
| `stg_trials` | plot | dbt, rules from `trait_dictionary` and `location_map` | int models |
| `int_trials` | plot, every trait as a column | dbt | Explorer, ML (`ml_ro`), agent SQL |
| `int_trait_plot_level` | plot × trait (agent-enabled numeric traits) | dbt | agent SQL |
| `int_trait_experiment_level` | variety × experiment × trait, mean of replicate plots, `n_plots` | dbt | `rank_varieties` (BLUP) |

Cleaning rules in `stg_trials`:

- names and locations lower-cased and trimmed; location mapped to a clean site and an environment (`ne`, `med`);
- a float trait outside `valid_min`/`valid_max` becomes NULL;
- a trait that is 0 for every plot of an experiment becomes NULL (it was not recorded, not measured as 0);
- `yield = COALESCE(finalyield, yield_total_t_ha)`, merged after cleaning.

Why averaging before ranking: varieties have 1–3 plots per trial. Averaging first means each variety counts once in the trial mean; otherwise varieties with more plots pull the mean towards themselves.

## 4. Orchestration (Dagster)

One code location, `potato_pipeline`, loaded with `load_from_defs_folder`. Every step is an asset, so Dagster shows lineage, freshness and history in one place.

| Asset / job | Trigger | Notes |
|---|---|---|
| ingestion (`trial_raw_data`, job `file_ingest`) | sensor on the incoming folder | dlt, Postgres destination |
| dbt models (groups `dbt_staging`, `dbt_intermediate`, `dbt_reference` for seeds) | eager: after upstream changes | `dbt build` runs models and tests together |
| `ml/oa/training_data` | eager: after `int_trials` | blocking checks: ≥ 200 rows, ≥ 50 varieties, 2 environments |
| `ml/oa/model` | job `train_oa_model`, weekly schedule (stopped by default) | check `not_worse_than_champion` (warn, 2% RMSE tolerance) |
| job `promote_oa_model` | manual | moves `@champion` |

Concurrency (`dagster.yaml`): at most 2 runs at once; at most 1 run tagged `cpu_heavy` (training) and 1 tagged `postgres: trial`, so training never competes with itself and loads never overlap.

Training is automatic; **promotion is not**. A model that serves predictions to breeders is changed by a person who has looked at it.

## 5. Machine learning design (`potato_ml`)

### 5.1 Separation of concerns

```
Task (what to predict)          ModelDef (how to fit)                Shared machinery
─────────────────────           ─────────────────────                ───────────────────────────────
target, numeric, categorical    estimator + defaults                  data.load(task)      one SQL load
leakage guard                   preprocess: SCALED | IMPUTED |        evaluate.group_folds GroupKFold by variety
group_col = variety             NATIVE_NAN (model decides)            evaluate.cross_validate (OOF table)
keys, table                     Optuna search space                   evaluate.summary     mean ± SE, per env,
registered_name                 baseline trial for tuning                                   per missing band
                                                                      tuning.tune          Optuna TPE
                                                                      tracking.*           MLflow logging
                                                                      train.train          final fit + register
```

- A new target (yield) is a new `Task` of about 15 lines. No other code changes.
- A new model is one `ModelDef` entry. It declares its own preprocessing: linear models and KNN get scaled and imputed inputs; random forest gets imputed inputs; XGBoost and LightGBM take missing values natively.
- The leakage guard refuses to build a task whose features include the target or a declared leakage column.

### 5.2 Evaluation protocol

- **GroupKFold by variety**, 5 folds: the score answers "how well does it predict a variety it has never seen?", which is the breeder's question. Random splits would let plots of the same variety sit in train and test and overstate accuracy.
- **Baselines** (global mean, environment mean): every model must beat them; a baseline is never put in production.
- **Metrics**: RMSE, MAE, R², Pearson r, and Spearman on variety means (does it rank varieties in the right order?), each as mean ± standard error over folds, overall, per environment and per band of missing traits.
- **Nested CV** for tuning (outer 5 × inner 3, 20 trials per fold): the reported tuned score never sees the data that chose the settings.
- **Missing data**: the threshold and imputation experiments decide how much missingness to accept in training; test plots are never dropped, so the score reflects real inputs.

### 5.3 From experiment to production

```
model_selection ──► selected_model.json (winner, excluding baselines)
                         │
train --model auto ──────┘──► tune (Optuna) ──► CV metrics ──► final fit on all data
                                                                  │
                                             MLflow run "oa/production":
                                             params, metrics, OOF table, tuning trials,
                                             model_schema.json, explainer sample,
                                             data snapshot (parquet) + fingerprint (hash)
                                                                  │
                                             registry "oa_prod" vN @challenger
                                                                  │ person decides
                                             @champion ◄──────────┘
                                                  │
                         SolanumAI ModelCatalog loads models:/oa_prod@champion,
                         reads model_schema.json, checks it against the form
```

**Handover.** A new installation starts from a backup of the development database and MLflow artifacts (MANUAL A8): trial data, dbt tables, the served model, every experiment and the Dagster history arrive in one restore, so nothing has to be loaded or trained before first use.

Reproducibility: each production run stores the exact training data snapshot, its hash, the git commit, the parameters and the selection run it came from (`model.selected_by`).

## 6. SolanumAI web app

- **FastAPI + Jinja + HTMX**: server-rendered pages, small JS files for the explorer and chat. No front-end build step, so any Python developer can maintain it.
- **ModelCatalog**: a background thread loads every live model from the MLflow registry, retrying every 60 s until all are loaded. The app starts and serves pages even if MLflow is down.
- **Schema alignment**: after loading, the catalog compares the model's feature list (from `model_schema.json`) with the form (`schemas.py`). A mismatch hides the model instead of predicting from the wrong inputs.
- **Registry metadata** (`registry.py`): display name, description, range and unit. What the model *is* comes from MLflow, so a retrained model with a new feature never disagrees with a hand-kept list.
- **Stores**: predictions, feedback, conversations and messages live in Postgres schema `app` (`app.predictions`, `app.chat_conversations`, `app.chat_messages`). The app role can read and write rows; only `app_owner` can change tables.
- **Sign-in**: password and/or Microsoft Entra ID (OIDC via Authlib). The settings validator refuses unsafe combinations at start-up: no method at all, password mode without a password, `common`/`organizations` tenants, or `consumers` without an allow-list.

## 7. Chat agent design (`potato_data_agent`)

A tool-calling agent, not retrieval (RAG): the data are numbers in tables, and the right answer is a computed one.

```
question + last N messages
        │
        ▼
  LLM (Ollama, OpenAI API, temperature 0) ── decides ──► tool call ──► result ──► LLM ... (max 6 rounds)
        │                                                  │
        ▼                                                  ├─ describe_data   what exists
  answer + tables + trace                                  ├─ run_sql         sqlglot-checked SELECT, read-only role
                                                           └─ rank_varieties  SQL (parameterised) ─► Rscript fit_blup.R
                                                                              REML/BLUP (statgenGxE / lme4) ─► JSON
```

Safety layers for SQL, from outside in:

1. Postgres role `agent_ro`: `default_transaction_read_only = on`, SELECT only on allowed schemas, no access to `app`, `dagster`, `mlflow`, `raw`.
2. sqlglot parse: one statement, SELECT only, allowed schemas only.
3. Statement time-out and a 50-row cap on what goes back to the LLM.

Runtime: the agent runs inside SolanumAI (no extra container). `AgentRunner` limits concurrent questions (`AGENT_MAX_CONCURRENT`) and warms up the LLM at start (reads the system prompt once so the first real question is faster), retrying until Ollama is reachable.

Why statgenGxE in R: it is the method breeders and reviewers already accept for multi-environment trials, it handles unbalanced trials, and it returns standard errors and heritability. Writing the same mixed model in Python would be harder to defend.

## 8. Security model

| Layer | Measure |
|---|---|
| Secrets | one file per secret in `secrets/<env>/`, git-ignored, mounted read-only at `/run/secrets`; `with-secrets.sh` turns them into env vars at start; never in images or `.env` |
| Database | one login role per job, least privilege (table below); `REVOKE ALL ... FROM PUBLIC`; no CREATE on `public` |
| Network | internal Docker network; host ports bound to 127.0.0.1 where possible; only SolanumAI is meant to be reachable by users |
| Web app | signed session cookie (8 h), `SameSite=Lax`, `Secure` behind HTTPS; API docs off in prod; every route except `/health` and sign-in needs a login |
| LLM | local only; read-only data access; no code execution tool |
| Models | only the ML team registers models (pickles run code on load) |
| Personal data | chats belong to a user and are only visible to that user; retention to be scheduled |

| Role | Can |
|---|---|
| `postgres` | superuser, used only by the init script and for maintenance |
| `dlt` | write `raw`, `raw_staging` |
| `dbt` | read `raw`; own `staging`, `intermediate`, `marts`, `reference` |
| `dg` | own `dagster` (run and event storage) |
| `mlflow` | own `mlflow` (tracking and registry tables) |
| `ml_ro` | read-only: dbt schemas, for training |
| `agent_ro` | read-only: dbt schemas, for the chat agent |
| `app_owner` | own `app` (creates the app tables) |
| `app` | read/write rows in `app`; read dbt schemas (Explorer) |

## 9. Key decisions

| Decision | Chosen | Over | Why | Cost |
|---|---|---|---|---|
| Database | Postgres 17, one database | DuckDB, DuckLake, ClickHouse | many users and services at once, roles and grants, Dagster and MLflow storage in the same place, managed option on Azure | one heavier service than DuckDB |
| Orchestrator | Dagster assets | cron scripts, Airflow | lineage, checks and history for data *and* models; dbt and dlt integrations | learning curve |
| Transformations | dbt | SQL in Python | tested, documented, versioned SQL; grants as config | — |
| Ingestion | dlt | pandas `to_sql` | schema evolution, load tracking, quarantine | — |
| Model tracking | MLflow with registry aliases | files on disk | comparable runs, versioned models, champion/challenger | one more service |
| Ranking | statgenGxE (R) via Rscript | Python mixed model | accepted method, SEs and heritability | R in the app image (bigger image) |
| Agent | tool-calling, in-process library | RAG, separate service | numbers must be computed; fewer services | one LLM call queue |
| LLM | local Ollama, 4B model | cloud API | data stay in Teagasc | slower answers without a GPU server |
| Web stack | FastAPI + HTMX | React SPA | one language, no front-end build | less rich UI widgets |
| Promotion | manual | automatic | a person signs off what breeders see | one manual step |
| Packaging | uv workspace (apps + packages) | one big package | each container installs only what it needs; shared code once | `--package` on every command |

## 10. Limits and what to revisit as it grows

| Today | Revisit when | Next step |
|---|---|---|
| One host, Docker Compose | more users or uptime targets | Azure Container Apps + Azure Database for PostgreSQL; images in Azure Container Registry |
| One LLM request at a time | more than a few chat users | a GPU server or an approved private endpoint; `AGENT_MAX_CONCURRENT` up |
| Models load once at start | frequent promotions | reload on alias change, or a small "reload" admin action |
| No CI | more than one developer | GitHub Actions: ruff, pytest, dbt build on a test DB, image build |
| Dagster and MLflow without login | shared network | keep them internal; put them behind the reverse proxy with SSO |
| Mixed site/country `location` values; unstandardised variety names | before trusting cross-site rankings | `location_map` clean-up; a variety alias seed |
| Prompt and SQL examples tuned by hand | more question types | an evaluation set of questions with expected answers, run on every change |
