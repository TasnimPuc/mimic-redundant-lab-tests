# Redundant Lab Test Detector — MIMIC-IV 🧪

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/bd-rooftop-solar-calculator/main/.github/health/badge.json)

Many inpatient lab tests are repeated routinely, and the repeat often comes back normal. This repo predicts, **from a
patient's earlier results of the same test**, whether the next result will be **normal** (inside the lab's reference
range). It then measures how many repeat tests could be skipped while staying safe, and which tests these are.

It uses the **full MIMIC-IV `hosp.labevents` table** (BigQuery). There is no subsampling for training or evaluation.

## Method
- **Rows:** every result of the `top_k_tests` (default 25) most frequent numeric tests that has an earlier result of
  the same test within 7 days (window functions run inside BigQuery).
- **One scale for all tests:** `r = (value − lower) / (upper − lower)` using each result's own reference range.
  `r ∈ [0, 1]` means normal, so one model covers every test and unit.
- **Features (past only):** last 3 values, time gaps, slope, mean/SD/min/max and share normal of the last 10 results,
  tests in the last 24 h, prior count, inpatient status, hours since admission, age, sex, hour of day, and the test
  identity as an embedding.
- **Models:** two clinician-style rules ("last result normal", "last 3 normal"), **XGBoost** (GPU, full training set
  through an iterator), and an **item-embedding MLP** (PyTorch, GPU).
- **Split:** by patient, 80/10/10.
- **Safety-first evaluation:** for a target precision (95/98/99%), the threshold is chosen on validation and applied
  to test. The report shows **coverage** (share of repeat tests skipped), **precision**, **abnormal results missed**
  and **markedly abnormal results missed** (more than 50% of the range width outside a limit). Results are also
  broken down per test.

## Run on Kaggle (~30–60 min on one T4)
1. Import `notebooks/kaggle_run.ipynb`. Set Accelerator **GPU T4** and Internet **On**.
2. Add-ons → **Google Cloud Services**: attach the account that has PhysioNet BigQuery access and tick **BigQuery** +
   **Cloud Storage**.
3. Set `project_id` in the Config cell, then **Run All**. At the end, unzip `results_for_github.zip` here as `results/`.

### Fast and resumable
- **BigQuery runs once.** `EXPORT DATA` writes the feature table as Parquet into a private, auto-created bucket
  (`gs://<project_id>-mimic-ckpt/mimic-redundant-lab-tests/`). Later sessions only download it.
- **Compact in memory:** features are stored as float16 (~2 bytes per value) and the training set sits on the GPU, so
  an epoch over the full table takes minutes.
- **Training continues where it stopped.** The MLP saves model, optimizer, scheduler, RNG and the *position inside the
  epoch* every few minutes. XGBoost saves the booster every few rounds. Run All again in a new session to continue.

## Outputs
- `results/REPORT.md`: discrimination, operating points, per-test table, and ROC/PR, calibration, trade-off and
  per-test figures.
- `lab_mlp.pth` (with thresholds per target precision) and `lab_xgb.ubj` are written to `/kaggle/working/labs/model/`
  and your bucket. **They are not published here** (see below).

## Local tests / CI
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
python -m pytest -q            # synthetic labevents in DuckDB: real SQL, rules, XGBoost + MLP with resume, report
python tools/build_notebook.py # regenerate the Kaggle notebook after editing src/
```

## Data, privacy and licence
- **MIMIC-IV:** Johnson A. et al., *Scientific Data* 10, 1 (2023). This is credentialed PhysioNet data: you need your
  own credentialing, CITI training and a signed DUA.
- This repository contains **code and aggregate metrics only**: no data, no patient-level outputs and no model weights.
  Rates computed from fewer than 10 results are not published. No data is sent to any online LLM API.
- Code: MIT licence.

**Limitation:** "normal" means inside the reference range. A normal result can still be clinically necessary, for
example to confirm that a treatment worked. The numbers are an upper bound on avoidable testing, not an ordering rule.
