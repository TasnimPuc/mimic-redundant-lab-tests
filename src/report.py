from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from .metrics import md


def build(out: Path, disc, ops, per_test, s: dict) -> str:
    rep = out / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in (out / "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    for f in (out / "tables").glob("*.csv"):
        shutil.copy(f, rep / f.name)
    c = s["config"]
    q = s["main_precision"]
    main = ops[(ops.target_precision == q) | ops.target_precision.isna()]
    text = f"""# Results — Redundant lab test detector (MIMIC-IV)

**Question:** given a patient's earlier results of the same test, will the next result be **normal** (inside the
lab's reference range)? If the model is confident, the test is a candidate for being skipped.

**Data:** full MIMIC-IV `hosp.labevents` via BigQuery — the {s['tests']} most frequent numeric tests with a reference
range; every result that has an earlier result of the same test within {c['max_gap_hours']:.0f} h
({s['rows']:,} results, {s['normal_rate']:.1%} normal). Split by patient {'/'.join(str(int(x * 100)) for x in c['split'])}.
Values are scaled to each test's reference range (r = 0 lower limit, r = 1 upper limit), so one model covers all tests.

## Data
{md(pd.DataFrame(s['split']))}

## Discrimination (test set, positive = normal)
{md(disc, '{:.4f}')}

![ROC/PR](figures/roc_pr.png) ![calibration](figures/calibration.png)

## How many tests could be skipped?
Thresholds are chosen on validation for a target precision and applied to test. `coverage` = share of repeat tests
skipped · `precision` = skipped tests that were really normal · `abnormal_missed` = share of all abnormal results that
would have been skipped · `marked_missed` = skipped tests far outside the range (> 50% of the range width beyond a limit).

**At {q:.0%} target precision (+ rule baselines):**

{md(main.drop(columns=['skipped']), '{:.4f}')}

All operating points:

{md(ops.drop(columns=['skipped']), '{:.4f}')}

![trade-off](figures/tradeoff.png)

## By test ({s['best_model']}, {q:.0%} target precision)
{md(per_test.drop(columns=['itemid']))}

![per test](figures/per_test.png)

---
"Normal" means inside the reference range. It does not mean the result was clinically unimportant: a stable value
can still be needed to confirm a decision. Treat these numbers as an upper bound on avoidable testing. They are not a
rule for ordering. Runtime {s['runtime_min']} min. Aggregate results only; no patient-level data or model weights in this repo.
"""
    (rep / "REPORT.md").write_text(text, encoding="utf-8")
    return text
