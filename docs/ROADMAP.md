# Status, value and roadmap

Version 1.0.0 candidate, 1 December 2026.

## 1. In one paragraph

Teagasc now has one platform that takes trial Excel files in and gives back a clean, tested trial database, models that are compared fairly and tracked, variety rankings from an accepted mixed model, and a web app where breeders predict, explore and ask questions in plain English. It runs on Teagasc hardware with open-source software only: no licence fees, no cloud AI, no trial data leaving the organisation. It is built so the next target (yield), the next trait, or the move to Azure is an extension, not a rebuild.

## 2. What it changes for the team

The "before" column describes typical manual practice; replace it with the team's own description and times in the meeting. Numbers marked *[measure]* should be timed on real tasks before they are quoted.

### Speed

| Task | Before (typical) | With the platform |
|---|---|---|
| Add a season's trial files to the combined dataset | copy, rename and merge spreadsheets by hand; check columns | drop the file in the incoming folder; loaded, cleaned and tested automatically *[measure: minutes]* |
| Find all plots of a variety, site or year range | filter several files | Explorer: six filters, one page, CSV export |
| Answer "how many / which / since when" questions | someone writes a query or a pivot table | ask in the chat; seconds to minutes depending on the LLM server *[measure]* |
| Rank varieties for a trait across trials | prepare data, run an R script, check output | one sentence in the chat; REML/BLUP with standard errors, heritability and caveats |
| Score a batch of new plots | not available | upload an Excel file, download predictions with the model version |
| Retrain a model on new data | not available, or rerun notebooks | one Dagster job, or a weekly schedule; data checks first; champion comparison after |

### New capabilities

- Predictions with an explanation per plot (what pushed the score up or down).
- Fair model comparison: grouped CV by variety, baselines, nested CV; every run reproducible from MLflow (data snapshot, code version, parameters).
- Plain-English questions over the full trial history, with every SQL query and R call visible for checking.
- Variety ranking with uncertainty: which varieties are really different from the top one, and which have too few trials to trust.
- A ready path to yield prediction (see [YIELD_FEATURES.md](YIELD_FEATURES.md)) and to AMMI, GGE, Finlay–Wilkinson and stability analyses: `statgenGxE`, already installed in the app, provides `gxeAmmi`, `gxeGGE`, `gxeFw` and `gxeStability`.

### Burden removed

- No more manual data cleaning for every analysis: range checks, location mapping and "not recorded" detection are rules, applied the same way every time.
- No question queue for the one person who knows SQL or R.
- No lost model versions or "which notebook produced this number".
- Bad input rows are quarantined and visible, not silently mixed in.

### Governance and risk

- Data stay on Teagasc machines; the LLM is local.
- Least-privilege database roles; the chat agent is read-only at three levels (database role, SQL parser, row cap).
- Secrets are files outside Git and images.
- A person approves every model before breeders see it; rollback is one job.
- Full history: every load, dbt test, training run and promotion is recorded in Dagster and MLflow.

### Cost

- Open-source stack (Postgres, dbt, dlt, Dagster, MLflow, FastAPI, R, Ollama): no licences.
- Runs on one machine today; the same containers move to Azure when needed.

## 3. Status

### Done

| Area | Delivered |
|---|---|
| Platform | Docker Compose stack, dev and prod settings, 11 secret files, one Postgres with 8 least-privilege roles (plus the superuser) and 9 schemas |
| Ingestion | dlt load of Excel files, valid / quarantine split, Dagster sensor on the incoming folder |
| Transformation | dbt staging and intermediate models, seeds for traits and locations, range and "not recorded" cleaning, environment tests, grants as code |
| ML library | `Task` / `ModelDef` design, 6 models + 2 baselines, grouped CV, metrics per environment and missing band, Optuna tuning, nested CV, MLflow logging, registry with champion / challenger |
| OA experiments | missing threshold, imputation, model selection, nested tuning, environment transfer, SHAP |
| Orchestration | Dagster assets for ingestion, dbt and ML; data checks before training; champion check after; weekly schedule; manual promotion job; concurrency limits |
| SolanumAI | sign-in (password, Microsoft-ready), model pages, single and Excel batch prediction, SHAP explanations, feedback, monitoring tab, Explorer with filters, frozen columns and CSV export, chat with history, delete and tool trace |
| Agent | tool-calling agent with `run_sql`, `describe_data`, `rank_varieties` (R statgenGxE), local LLM through Ollama (container or host), warm-up and retries |
| Docs | README, manual, design, reference, this roadmap, yield feature analysis, slides |
| Ready on first start | one restore command loads the handover backup: trial data, the served OA model, all experiments and history; predictions, Explorer and chat work at once |
| Install tested | clean install from Git with production settings; the two problems it found (database SSL setting, app tables) are fixed |

### Not done yet (before production use)

| Item | Why it matters | Effort |
|---|---|---|
| Wire `ms-client-secret` (in `make_secrets.py` or by hand, and in the `solanumai` secrets) | Microsoft sign-in cannot start without it | S |
| Rotate every prod secret; never reuse values that were once in Git | old values are in Git history | S |
| Nightly backup and one tested restore | data safety | S |
| HTTPS in front of SolanumAI, `COOKIE_SECURE=true`; Dagster, MLflow and Postgres on internal addresses only | no-login services must not be reachable | S–M |
| Chat retention period agreed and scheduled (GDPR) | chats are personal data | S |
| Agent guard: no tool call → no numeric answer; flag truncated results | prevents invented numbers | S |
| Prompt fixes: full top group, 2 decimals, trait labels, `env_type` is a region not a place | answer quality | S |
| Chat history window 40 → about 10 messages | fits the 8k context of a small LLM | S |
| Static file cache-busting | users see new JS/CSS without Ctrl+F5 | S |
| SolanumAI depends on `potato-ml` (pulls Optuna, experiments); depend on scikit-learn, `xgboost-cpu`, lightgbm only | smaller, safer app image | S |
| Tag v1.0.0 and record a short walkthrough video for new users | a fixed reference point; faster onboarding | S |

### Known data issues

| Issue | Effect | Fix |
|---|---|---|
| `location` mixes sites and countries (`oak park`, `uk`, `france`) | site comparisons and weather joins are ambiguous | clean `location_map`; add a site table with coordinates |
| Variety names not standardised (named form vs breeding code) | one variety's trials split across two names in rankings | a variety alias seed, agreed with breeders |
| `eyedepth` scoring direction unconfirmed | ranking direction for that trait | confirm with Teagasc |
| Grading-machine columns sparse (recent, some sites) | low coverage for those traits | keep; use where present |

## 4. Roadmap

Effort: S ≤ 2 days, M ≤ 2 weeks, L > 2 weeks.

### Now (December 2026 – January 2027): make it safe to depend on

| Item | Effort | Outcome |
|---|---|---|
| Everything in "Not done yet" | M total | production-ready v1.0 |
| CI on every change: ruff, pytest, `dbt build` on a test database, image build | M | changes cannot silently break the pipeline |
| Objective check of `rank_varieties`: same model in statsmodels; forward validation (train on years < Y, predict Y; BLUP vs raw mean); blind review by Teagasc experts, with pass criteria fixed first | M | rankings that can be defended in a review |
| Variety and location standardisation | S–M | trustworthy cross-site rankings |
| Trial-file upload page in SolanumAI (the folder sensor stays) | S | no file-share access needed |

### Next (Q1 – Q2 2027): new value

| Item | Effort | Outcome |
|---|---|---|
| Yield model, question B (known varieties in new trials), as in YIELD_FEATURES.md | M | yield forecasts with honest validation |
| Weather and soil covariates per trial (Met Éireann, ERA5, SoilGrids) | M | the "E" in GxE; better yield and OA models |
| AMMI / GGE biplots, Finlay–Wilkinson and stability (Wricke, Lin & Binns) as agent tools and app pages | M | the analyses the team already uses, on demand, on all data |
| Relative-performance mart (`fct_variety_trial_relative_performance`) and aggregate tables (variety × location / year / environment) | S–M | faster dashboards and questions |
| Stats dashboard page | S–M | season overview at a glance |
| Question evaluation set for the agent, run on every prompt change | S | measured, not felt, agent quality |

### Later (2027+): scale and reach

| Item | Effort | Outcome |
|---|---|---|
| Move to Azure: Container Apps, Azure Database for PostgreSQL, Container Registry, Entra ID sign-in | M–L | uptime, more users, managed backups |
| GPU LLM server or an approved private model endpoint | M | chat answers in seconds; more users at once |
| Genomic or pedigree data for new-variety prediction (question C) | L | earlier selection decisions |
| Other crops or programmes on the same platform | M per crop | reuse of everything above |

## 5. What the IT team would need to keep it running and growing

A platform like this is new to the organisation. In the first year it needs someone who owns it end to end: the code, the data contracts with the breeders, and the infrastructure.

| Responsibility | Typical work |
|---|---|
| Operate | deployments, backups and restore tests, secret rotation, monitoring, upgrades of Postgres, Dagster, MLflow and Ollama |
| Data | new trial formats, new traits and sites in the seeds, data-quality fixes with the breeders |
| Models | retraining review, promotion, yield and new targets, explaining results to scientists |
| Agent | prompt and tool improvements, new analysis tools (AMMI, GGE), evaluation set |
| People | training breeders and analysts, writing and updating the docs, supporting other teams who want the same |

A first 90 days, if the platform is adopted:

| Days | Focus |
|---|---|
| 0–30 | production hardening ("Not done yet"), CI, backups, server install, first users trained |
| 31–60 | ranking validation with Teagasc experts; variety and location standardisation; upload page |
| 61–90 | yield model (question B) with weather covariates; AMMI / GGE tools; review with the breeders |

## 6. Risks

| Risk | Mitigation |
|---|---|
| Knowledge held by one person | these docs; CI; pair work with an IT colleague in the first months |
| Small local LLM gives a wrong answer | read-only tools, visible trace, guard against answers without tool calls, evaluation set; humans decide |
| Model trusted beyond its validity | grouped CV by variety, per-region metrics, manual promotion, explanations shown with every prediction |
| Data quality in source files | quarantine, dbt tests, `trait_dictionary` ranges, data checks before training |
| No-login admin services exposed | internal network only; reverse proxy with SSO if they must be reached |
