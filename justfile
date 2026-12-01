# Short commands for the Potato GxE platform. `just --list` shows them all.
# Every recipe prints the full command first, so you can also copy it without just.
#
#   just up                  dev (default)
#   just env=prod up         prod
#
# Windows: run from Git Bash, or let just call Git Bash (windows-shell below).

set shell := ["bash", "-cu"]
set windows-shell := ["C:/Program Files/Git/bin/bash.exe", "-cu"]

env := "dev"
dc := "docker compose --env-file .env." + env + " -f compose.yaml -f compose." + env + ".yaml"
dbt_dir := "/app/apps/dbt/transformation"
ml := "uv run --package potato-ml --extra experiments python -m"

# connection for ML commands run on the host against the DEV stack (Postgres on 5432, MLflow on 5000)
ml_env := "DB_HOST=localhost DB_PORT=5432 DB_NAME=potato_dev ML_USER=ml_ro ML_PASSWORD_FILE=secrets/dev/ml-password MLFLOW_TRACKING_URI=http://localhost:5000"

# list the recipes
default:
    @just --list

# --- setup -----------------------------------------------------------------

# create missing secret files in secrets/<env>/ (never overwrites)
secrets:
    uv run python scripts/make_secrets.py {{env}}

# build the images one at a time (parallel builds lock the uv cache)
build:
    {{dc}} build pipeline-core
    {{dc}} build mlflow
    {{dc}} build solanumai

# --- run -------------------------------------------------------------------

# start everything (LLM on the host)
up:
    {{dc}} up -d

# start everything with the Ollama container (set LLM_BASE_URL=http://ollama:11434/v1)
up-llm:
    {{dc}} --profile llm up -d

# stop everything, keep all data
stop:
    {{dc}} stop

# remove containers and network; keeps ALL data volumes (never -v)
down:
    {{dc}} down --remove-orphans

# fresh containers with the same data: down, then up (prod: run `just env=prod build` first after code changes)
fresh: down up

# status of every service
ps:
    {{dc}} ps

# follow the log of one service, e.g. just logs solanumai
logs service:
    {{dc}} logs -f --tail 200 {{service}}

# restart one service, e.g. just restart solanumai
restart service:
    {{dc}} restart {{service}}

# recreate one service after a settings or secret change
recreate service:
    {{dc}} up -d --force-recreate {{service}}

# --- data ------------------------------------------------------------------

# run dbt in the pipeline container, e.g. just dbt build / just dbt test --select int_trials
dbt +args:
    {{dc}} exec -w {{dbt_dir}} pipeline-core with-secrets dbt {{args}}

# Postgres shell as the superuser
psql:
    {{dc}} exec postgres sh -c 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'

# --- ML (runs on the host against the dev stack) ----------------------------

# the OA experiments in order: missing threshold, imputation, model selection, nested tuning
experiments:
    {{ml_env}} {{ml}} potato_ml.experiments.oa.missing_threshold
    {{ml_env}} {{ml}} potato_ml.experiments.oa.imputation
    {{ml_env}} {{ml}} potato_ml.experiments.oa.model_selection
    {{ml_env}} {{ml}} potato_ml.experiments.oa.tuning

# tune, train, register and promote the production OA model (winner of model selection)
train-prod trials="40":
    {{ml_env}} {{ml}} potato_ml.train --task oa --model auto --tune {{trials}} --register --promote
    {{dc}} restart solanumai

# SHAP importance of the served model
xai:
    {{ml_env}} {{ml}} potato_ml.experiments.oa.xai

# --- maintenance -----------------------------------------------------------

# database dump and MLflow artifacts into backups/<env>/
backup:
    mkdir -p backups/{{env}}
    {{dc}} exec postgres sh -c 'pg_dump -U "$POSTGRES_USER" -Fc -d "$POSTGRES_DB" -f /backups/db_$(date +%F).dump'
    MSYS_NO_PATHCONV=1 docker run --rm -v potato_mlflow_artifacts_{{env}}:/v:ro -v "$PWD/backups/{{env}}":/b debian:bookworm-slim tar czf /b/mlartifacts_$(date +%F).tgz -C /v .
    ls -lh backups/{{env}}

# restore a backup into a NEW installation (MANUAL A8), e.g. just env=prod restore 2026-11-30
restore date:
    @if docker volume inspect potato_pgdata_{{env}} >/dev/null 2>&1; then echo "potato_pgdata_{{env}} already exists: restore is for a new installation (MANUAL A8, C4)"; exit 1; fi
    @test -f backups/{{env}}/db_{{date}}.dump && test -f backups/{{env}}/mlartifacts_{{date}}.tgz || { echo "put db_{{date}}.dump and mlartifacts_{{date}}.tgz in backups/{{env}}/"; exit 1; }
    {{dc}} create
    {{dc}} start postgres
    until {{dc}} logs postgres 2>&1 | grep -q "PostgreSQL init process complete"; do sleep 2; done; sleep 5
    {{dc}} exec postgres sh -c 'pg_restore -U "$POSTGRES_USER" -d "$POSTGRES_DB" --clean --if-exists /backups/db_{{date}}.dump'
    MSYS_NO_PATHCONV=1 docker run --rm -v potato_mlflow_artifacts_{{env}}:/v -v "$PWD/backups/{{env}}":/b debian:bookworm-slim sh -c 'cd /v && tar xzf /b/mlartifacts_{{date}}.tgz'
    {{dc}} up -d
    {{dc}} ps

# run the tests (host)
test:
    uv run pytest

# lint and format check (host)
lint:
    uv run ruff check .
    uv run ruff format --check .
