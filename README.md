# PipelineGuardian

PipelineGuardian is an automated engineering-correctness auditor for machine learning notebooks (`.ipynb`) and Python scripts (`.py`). It detects silent methodological bugs—such as fitting preprocessors before `train_test_split`, dataset-wide `fillna` statistics, missing random seeds, and validation-strategy mismatches—with typed, evidence-backed findings rather than opaque composite scores.

For the full technical, architectural, and Phase 10 empirical review, see **[PROJECT_REVIEW.md](PROJECT_REVIEW.md)** and the consolidated audit archive in **[audit/ARCHIVE.md](audit/ARCHIVE.md)**.

> **Release Tag Note (`pre-ast-hybrid-fix`):** Git tag `pre-ast-hybrid-fix` preserves the `main` branch state immediately prior to the AST split-line ordering fix (`leakage_detector._find_split_line`) and `hybrid_router` LLM category-filter fix. Phase 10 was **not** re-run after these fixes.

---

## Production Scope vs. Research Harness

PipelineGuardian shares core detectors across two entrypoints:

1. **Production CLI / FastAPI / Web UI ([pipelineguardian/agent.py](pipelineguardian/agent.py)):**
   - **Preprocessing leakage** ([leakage_detector.py](pipelineguardian/tools/leakage_detector.py)): AST detection of `StandardScaler`/encoder/imputer `.fit()` or `.fit_transform()` before `train_test_split`, full-dataset `fillna` statistics, and target columns inside explicit `X = df[[...]]` lists.
   - **Reproducibility** ([reproducibility_checker.py](pipelineguardian/tools/reproducibility_checker.py)): missing `random_state` (including `KFold`/`StratifiedKFold` with `shuffle=True`), unseeded PyTorch, NumPy (`seed` / `default_rng`), and Python `random`, plus `requirements.txt` version-pin checks when `--project-dir` is supplied via CLI *(not invoked on API uploads where `project_dir=None`)*.
   - **Schema inspection** ([schema_inspector.py](pipelineguardian/tools/schema_inspector.py)): optional pandas inspection of an uploaded CSV for timestamp columns, repeated group IDs, and target imbalance (`< 10%`).
   - **Conditional validation-strategy review** ([validation_strategy_reviewer.py](pipelineguardian/tools/validation_strategy_reviewer.py)): invokes `qwen/qwen3.8-27b` (via Groq and LangChain) **only** when `schema_inspector` detects a timestamp, group, or imbalance signal.

2. **Four-Architecture Research Harness ([pipelineguardian/conditions.py](pipelineguardian/conditions.py)):**
   - Compares `rule_only`, `llm_only`, `llm_with_context` (fact-only AST + schema summary via [context_builder.py](pipelineguardian/tools/context_builder.py)), and `hybrid` ([hybrid_router.py](pipelineguardian/tools/hybrid_router.py)).
   - Includes deterministic **data overlap** ([overlap_detector.py](pipelineguardian/tools/overlap_detector.py)) and **multi-test** ([multitest_detector.py](pipelineguardian/tools/multitest_detector.py)) checks, which are **not** active in the production CLI/API (`agent.py`).
   - [eval/learned_detector/](eval/learned_detector/README.md) is an **isolated exploratory module** (RF, Logistic Regression, Plain-PyTorch GIN) and is **not** integrated into the production CLI, API, or four-architecture evaluation.

```text
                    Notebook / Script
                           │
                    notebook_parser
                           │
         ┌─────────────────┴─────────────────┐
         │ Production (agent.py)             │ Research Harness (conditions.py)
         ▼                                   ▼
  leakage + reproducibility           rule_only | llm_only | llm_with_context | hybrid
  + optional schema_inspector         (adds overlap_detector, multitest_detector,
  + conditional validation LLM         and fact-only NotebookContext)
```

---

## Output Format

Every finding is emitted as a typed `Issue` ([pipelineguardian/models.py](pipelineguardian/models.py)):

- `check_name`, `category`, `source`, `severity` (`high` | `medium` | `low`)
- `confidence`: `deterministic` (AST/regex rule) or `inferred` (LLM reasoning)
- `message`, `evidence`, `line`, `cell`, `suggested_fix`

---

## Evaluation Highlights

Detailed source-verified figures and methodology are documented in [PROJECT_REVIEW.md](PROJECT_REVIEW.md) and [audit/ARCHIVE.md](audit/ARCHIVE.md).

### 1. Synthetic Deterministic Fixtures (`eval/eval.py`)

40 controlled `.py` fixtures ([eval/synthetic_notebooks/](eval/synthetic_notebooks/), [eval/expected.json](eval/expected.json)) testing deterministic rule behavior:

```bash
python -m eval.eval
# Precision: 1.0  Recall: 1.0  F1: 1.0  (TP=21 FP=0 FN=0)
```

*(Controlled fixtures only—not evidence of real-world generalization; see [PROJECT_REVIEW.md](PROJECT_REVIEW.md#43-dedicated-sub-benchmarks--exploratory-learned-detector) for the fixture `39_multitest_clean_validation_test.py` caveat.)*

### 2. Yang et al. (2022) Corpus — Phase 10 Common-Population Comparison ($N = 62$)

From 100 Yang ground-truth notebooks (`eval/yang_corpus/notebooks/` is gitignored externally), 14 were excluded at curation (13 AST syntax errors + 1 >28,000-char file), leaving an 86-notebook manifest ([eval/phase9_manifest.json](eval/phase9_manifest.json)). Under Groq `qwen/qwen3.8-27b` (`temperature=0`, `max_tokens=1500`, `K=3` runs, `7,000` ITPM preflight cap / `1,000` OTPM rate limit), 24 notebooks had $\ge 1$ deferred run, yielding **$N = 62$ common scored notebooks** ([eval/phase10_common_evaluation.json](eval/phase10_common_evaluation.json)):

| Architecture | Macro-$F_1$ | Preprocessing $F_1$ (P / R) | Overlap $F_1$ (P / R) | Multi-Test $F_1$ (P / R) |
|---|---:|---|---|---|
| **`llm_with_context`** | **0.4944** | **0.7442** (0.5926 / 1.0000) | 0.0000 (0.0000 / 0.0000) | **0.7391** (0.5862 / 1.0000) |
| **`llm_only`** | **0.4411** | 0.7111 (0.5517 / 1.0000) | 0.0000 (0.0000 / 0.0000) | 0.6122 (0.4688 / 0.8824) |
| **`hybrid`** | **0.4174** | 0.5000 (0.3333 / 1.0000) | **0.1000** (0.0625 / 0.2500) | 0.6522 (0.5172 / 0.8824) |
| **`rule_only`** | **0.3757** | 0.6923 (**0.9000** / 0.5625) | 0.0000 (0.0000 / 0.0000) | 0.4348 (**0.8333** / 0.2941) |

- **Key Statistical Finding ([eval/statistical_results.json](eval/statistical_results.json)):** `llm_with_context` improves Macro-$F_1$ over `llm_only` by $+0.0533$ (95% bootstrap CI $[+0.0125, +0.1027]$, $p = 0.0218$). Raw McNemar $p = 0.0391$ on `multi` does not survive Holm ($0.4297$) or BH-FDR ($0.1172$) correction.
- **Known Limitations:** `hybrid` suffered 32 `pre` FPs due to missing `categories_only` output filtering in `llm_context_auditor.py` / `hybrid_router.py` (with unlogged API token counts); [eval/experiment_config.yaml](eval/experiment_config.yaml) remains `UNFROZEN` because [eval/real_world_reproducibility/](eval/real_world_reproducibility/agreement_results.json) has 0 notebooks collected and Cohen's kappa is `NOT RUN`.

### 3. Curated Sub-Benchmarks

- **Reproducibility (`N = 20`, [eval/reproducibility_benchmark_results.json](eval/reproducibility_benchmark_results.json)):** `1.0000` F1 with benchmark inline-pip check; `0.9333` F1 with `reproducibility_checker.py` alone.
- **Validation Strategy (`N = 11`, [eval/validation_benchmark/results_latest.json](eval/validation_benchmark/results_latest.json)):** `10/11` (`90.91%`, `qwen/qwen3.8-27b`).

---

## Setup & Usage

### Installation

```bash
python -m venv venv
# macOS/Linux: source venv/bin/activate
# Windows:     venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env   # add GROQ_API_KEY
```

> **Dependency Note:** `eval/run_statistical_evaluation.py` (and `tests/test_statistics_reproducibility.py`) requires `scipy`, and FastAPI `TestClient` (`tests/test_api.py`) requires `httpx`, neither of which is currently pinned in [requirements.txt](requirements.txt).

### CLI

```bash
python -m pipelineguardian.cli audit path/to/notebook.ipynb
python -m pipelineguardian.cli audit path/to/script.py --data data.csv --target churn --project-dir . --json
```

Exit codes: `0` (no high-severity issues), `1` (one or more high-severity issues), `2` (audit execution error).

### FastAPI Server

```bash
uvicorn pipelineguardian.api:app --reload
```

Endpoints: `GET /health` and `POST /audit` (`source_file`, optional `data_file`, optional `target_col`).

### Tests

```bash
pytest tests/ -v
# If scipy is not installed in your environment:
pytest tests/ --ignore=tests/test_statistics_reproducibility.py -v
```

---

## Live Demo

- **Frontend:** https://pipelineguardian-eight.vercel.app/ *(includes JWT-based authentication via [AuthPage.tsx](frontend/src/pages/AuthPage.tsx) and [pipelineguardian/auth/](pipelineguardian/auth/router.py) protecting `/audit`)*
- **Backend:** https://pipelineguardian-api-sqs3.onrender.com/ *(Render free tier; cold start ~30–50s)*

Suggested synthetic fixtures in [eval/synthetic_notebooks/](eval/synthetic_notebooks/) for production CLI/API testing:
- `01_scaler_leak.py` (preprocessing leakage)
- `07_missing_random_state.py` (reproducibility)
- `12_group_leak_random_split.py` *(requires supplying `--data` / CSV upload with a group column to trigger `schema_inspector` + `validation_strategy_reviewer`)*

*(Research-only examples such as `19_multitest_repeated_peek.py` require `pipelineguardian.conditions.run_audit`.)*

---

## Stack

Python · Python AST · FastAPI · Uvicorn · Pydantic · Pandas · `nbformat` · Pytest · LangChain · Groq (`qwen/qwen3.8-27b`)
