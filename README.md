# Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection

Replication package for the paper: *"Representation Matters: Multi-View Code Representations for More Effective AI-Assisted Refactoring Detection"*

## Overview

This repository provides the dataset, construction pipeline, and evaluation code for a multi-view framework that combines sequential (token-level) and structural (AST-level) code representations to detect quality-improving refactorings in Python code.

**Three pipelines are evaluated:**

| Pipeline     | Representation                                 | F1 Score           |
|--------------|------------------------------------------------|--------------------|
| Sequential   | CodeReviewer (T5 encoder, 768-d)               | 0.690 ± 0.036      |
| Structural   | Stacked GCN on ASTs (384-d)                    | 0.772 ± 0.038      |
| **Multi-view** | **Frozen concatenation (1152-d) → MLP**      | **0.862 ± 0.020**  |

## Repository Contents

| File | Description |
|------|-------------|
| `build_dataset.py` | Dataset construction pipeline: mines 24 Python repos, computes 5 quality dimensions, applies the 3-of-5 labeling rule, and samples 6,000 pairs |
| `experience.py` | Full 10-fold cross-validation experiment: trains and evaluates all 3 pipelines |
| `dataset.csv` | Pre-built dataset (6,000 function pairs, 1,268 positive / 4,732 negative) |
| `dim_data.pkl` | Intermediate dimension data for all 52,812 mined pairs (columns: `valid`, `n_worsen`, `d1`–`d5`) |
| `results.json` | 10-fold CV results (the run reported in the paper) |
| `requirements.txt` | Python dependencies |

## Dataset

**6,000** Python function-level before/after pairs extracted from **24** popular open-source repositories.

### Labeling Rule (3-of-5)

Each pair is evaluated on 5 binary quality dimensions:

| Dim | Criterion | Improvement condition |
|-----|-----------|----------------------|
| D1 | Cyclomatic Complexity | CC decreases |
| D2 | Lines of Code | LOC decreases |
| D3 | Nesting Depth | Nesting decreases |
| D4 | Maintainability Index | MI increases by >1 point |
| D5 | Refactor Intent | Commit message matches 24-keyword regex |

**Label:** `y = 1` if **≥3 dimensions improve** AND **0 dimensions regress**.

### Repositories

pytest, requests, flask, click, django, black, cryptography, httpx, werkzeug, aiohttp, jinja, starlette, fastapi, poetry, pydantic, scrapy, tornado, paramiko, celery, sqlalchemy, mitmproxy, uvicorn, attrs, marshmallow

## Reproduction

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Build the dataset (optional — pre-built dataset is included)

```bash
python build_dataset.py
```

This mines all 24 repositories via PyDriller and produces `dataset.csv` and `dim_data.pkl`. Mining takes several hours depending on network speed and hardware.

### 3. Run the experiment

```bash
python experience.py dataset.csv results.json
```

Runs 10-fold stratified group CV with the CodeReviewer sequential encoder. Requires a CUDA-capable GPU (tested on NVIDIA A100-SXM4-80GB).

### Hardware Requirements

- **GPU:** NVIDIA GPU with ≥16 GB VRAM (A100 recommended)
- **Runtime:** ~50 minutes on A100 for full 10-fold CV

## Evaluation Protocol

- **10-fold Stratified Group CV** (`StratifiedGroupKFold`, seed=42)
- **Stratification:** By label `y` (maintains 21.1% positive rate per fold)
- **Grouping:** By commit hash (prevents data leakage)
- **Inner validation:** 80/20 split within each training fold for early stopping (monitored on validation AUC)
- **Metrics:** F1, Accuracy, AUC-ROC, Precision, Recall (all on positive class)

## Citation

If you use this dataset or code, please cite the paper.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
