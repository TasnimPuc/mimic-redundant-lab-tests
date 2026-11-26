"""Project-specific texts for tools/build_notebook.py."""
ACCELERATOR = "nvidiaTeslaT4"
PROBES = ["mimiciv_3_1_hosp.labevents", "mimiciv_hosp.labevents"]

INTRO = """# 🧪 Redundant Lab Test Detector — MIMIC-IV (Kaggle)

Predicts from a patient's **earlier results of the same test** whether the **next result will be normal**, so that
confidently-normal repeat tests can be flagged as candidates to skip. Uses the **full `labevents` table**.

**Before Run All**
1. Accelerator **GPU T4** · Internet **On**.
2. Add-ons → **Google Cloud Services** → attach the Google account with PhysioNet BigQuery access → tick
   **BigQuery** and **Cloud Storage**.
3. Set `project_id` in the Config cell.

**Resume:** the BigQuery result (Parquet), the XGBoost booster and the MLP (model + optimizer + position inside the
epoch) are kept in a private bucket (`gs://<project_id>-mimic-ckpt/mimic-redundant-lab-tests/`). If the session stops,
**Run All** again: BigQuery is skipped and training continues where it stopped.

Pipeline (~30–60 min on T4): BigQuery window features on the full table → compact float16 arrays → rule baselines →
XGBoost (GPU) → item-embedding MLP (GPU) → skip-safely operating points → per-test table → report."""

CONFIG = """import sys
sys.path.insert(0, "/kaggle/working/repo")
from src.config import Config

cfg = Config(
    project_id="mimic-cxr-training",   # <-- your GCP project ID (billing + BigQuery); bucket is created automatically
    work_dir="/kaggle/working/labs",
    top_k_tests=25,                    # most frequent numeric tests with a reference range
    epochs=4, batch_size=16384,        # MLP
    run_xgb=True, xgb_rounds=600,      # XGBoost baseline on the full training set
    main_precision=0.98,               # skip only when >= 98% of skipped tests were normal (on validation)
    run_name="main",                   # change to start a fresh set of checkpoints
)
cfg"""
