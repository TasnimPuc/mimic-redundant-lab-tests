# Results — Redundant lab test detector (MIMIC-IV)

**Question:** given a patient's earlier results of the same test, will the next result be **normal** (inside the
lab's reference range)? If the model is confident, the test is a candidate for being skipped.

**Data:** full MIMIC-IV `hosp.labevents` via BigQuery — the 25 most frequent numeric tests with a reference
range; every result that has an earlier result of the same test within 168 h
(57,376,010 results, 58.5% normal). Split by patient 80/10/10.
Values are scaled to each test's reference range (r = 0 lower limit, r = 1 upper limit), so one model covers all tests.

## Data
| part | results | normal_rate |
|---|---|---|
| train | 46,021,305 | 0.585 |
| val | 5,608,566 | 0.586 |
| test | 5,746,139 | 0.586 |

## Discrimination (test set, positive = normal)
| model | n | normal | normal_rate | auroc | auroc_95ci | auprc | brier | ece |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 5,746,139 | 3,365,423 | 0.5857 | 0.9624 | 0.9617–0.9632 | 0.9705 | 0.0728 | 0.0010 |
| MLP (item embedding) | 5,746,139 | 3,365,423 | 0.5857 | 0.9620 | 0.9612–0.9627 | 0.9701 | 0.0732 | 0.0006 |

![ROC/PR](figures/roc_pr.png) ![calibration](figures/calibration.png)

## How many tests could be skipped?
Thresholds are chosen on validation for a target precision and applied to test. `coverage` = share of repeat tests
skipped · `precision` = skipped tests that were really normal · `abnormal_missed` = share of all abnormal results that
would have been skipped · `marked_missed` = skipped tests far outside the range (> 50% of the range width beyond a limit).

**At 98% target precision (+ rule baselines):**

| model | target_precision | threshold | coverage | precision | abnormal_missed | marked_missed |
|---|---|---|---|---|---|---|
| XGBoost | 0.9800 | 0.9318 | 0.3572 | 0.9800 | 0.0172 | 0.0014 |
| MLP (item embedding) | 0.9800 | 0.9366 | 0.3528 | 0.9801 | 0.0170 | 0.0014 |
| Rule: last result normal | – | 0.5000 | 0.5849 | 0.9018 | 0.1386 | 0.0107 |
| Rule: last 3 results normal | – | 0.5000 | 0.4316 | 0.9376 | 0.0650 | 0.0048 |

All operating points:

| model | target_precision | threshold | coverage | precision | abnormal_missed | marked_missed |
|---|---|---|---|---|---|---|
| XGBoost | 0.9500 | 0.7875 | 0.4995 | 0.9499 | 0.0604 | 0.0033 |
| XGBoost | 0.9800 | 0.9318 | 0.3572 | 0.9800 | 0.0172 | 0.0014 |
| XGBoost | 0.9900 | 0.9699 | 0.2539 | 0.9901 | 0.0061 | 0.0008 |
| MLP (item embedding) | 0.9500 | 0.7902 | 0.4979 | 0.9500 | 0.0601 | 0.0033 |
| MLP (item embedding) | 0.9800 | 0.9366 | 0.3528 | 0.9801 | 0.0170 | 0.0014 |
| MLP (item embedding) | 0.9900 | 0.9729 | 0.2455 | 0.9901 | 0.0059 | 0.0008 |
| Rule: last result normal | – | 0.5000 | 0.5849 | 0.9018 | 0.1386 | 0.0107 |
| Rule: last 3 results normal | – | 0.5000 | 0.4316 | 0.9376 | 0.0650 | 0.0048 |

![trade-off](figures/tradeoff.png)

## By test (XGBoost, 98% target precision)
| test | n | normal_rate | coverage | precision | marked_missed |
|---|---|---|---|---|---|
| Magnesium (Blood) | 227,216 | 0.922 | 0.740 | 0.983 | 0.002 |
| MCV (Blood) | 261,250 | 0.775 | 0.663 | 0.993 | 0.000 |
| Potassium (Blood) | 279,923 | 0.904 | 0.605 | 0.970 | 0.002 |
| MCH (Blood) | 261,232 | 0.724 | 0.599 | 0.993 | 0.000 |
| Sodium (Blood) | 277,598 | 0.834 | 0.597 | 0.978 | 0.001 |
| Anion Gap (Blood) | 266,720 | 0.867 | 0.552 | 0.975 | 0.001 |
| Creatinine (Blood) | 277,104 | 0.638 | 0.496 | 0.988 | 0.002 |
| RDW (Blood) | 261,024 | 0.557 | 0.479 | 0.993 | 0.000 |
| Alanine Aminotransferase (ALT) (Blood) | 80,876 | 0.627 | 0.477 | 0.983 | 0.007 |
| Chloride (Blood) | 274,297 | 0.768 | 0.451 | 0.971 | 0.001 |
| Bicarbonate (Blood) | 267,411 | 0.771 | 0.434 | 0.969 | 0.001 |
| Platelet Count (Blood) | 266,668 | 0.613 | 0.431 | 0.984 | 0.000 |
| MCHC (Blood) | 261,262 | 0.658 | 0.379 | 0.976 | 0.000 |
| Asparate Aminotransferase (AST) (Blood) | 81,661 | 0.600 | 0.375 | 0.976 | 0.009 |
| Calcium, Total (Blood) | 214,865 | 0.662 | 0.321 | 0.973 | 0.002 |
| Urea Nitrogen (Blood) | 273,973 | 0.509 | 0.289 | 0.977 | 0.001 |
| White Blood Cells (Blood) | 261,541 | 0.575 | 0.205 | 0.963 | 0.005 |
| RDW-SD (Blood) | 151,524 | 0.283 | 0.185 | 0.988 | 0.001 |
| Phosphate (Blood) | 213,765 | 0.676 | 0.094 | 0.955 | 0.003 |
| PT (Blood) | 113,982 | 0.262 | 0.075 | 0.962 | 0.009 |
| INR(PT) (Blood) | 114,009 | 0.252 | 0.057 | 0.962 | 0.011 |
| Hematocrit (Blood) | 277,339 | 0.159 | 0.029 | 0.963 | 0.002 |
| Hemoglobin (Blood) | 263,432 | 0.138 | 0.029 | 0.974 | 0.002 |
| Red Blood Cells (Blood) | 261,251 | 0.129 | 0.024 | 0.967 | 0.002 |
| Glucose (Blood) | 256,216 | 0.320 | 0.002 | 0.920 | 0.022 |

![per test](figures/per_test.png)

---
"Normal" means inside the reference range. It does not mean the result was clinically unimportant: a stable value
can still be needed to confirm a decision. Treat these numbers as an upper bound on avoidable testing. They are not a
rule for ordering. Runtime 8.7 min. Aggregate results only; no patient-level data or model weights in this repo.
