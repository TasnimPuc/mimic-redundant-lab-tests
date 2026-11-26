"""MIMIC-IV labevents -> one row per lab result that has an earlier result of the same test (<= 7 days).

All values are expressed relative to the lab's own reference range:  r = (value - lower) / (upper - lower),
so r in [0, 1] means "normal" for every test and unit. Label = the CURRENT result is normal. Features use only
earlier results (window functions run inside BigQuery on the full table), patient age/sex and timing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger(__name__)

_W = "PARTITION BY subject_id, itemid ORDER BY ts, valuenum"
_PREV10 = f"OVER ({_W} ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING)"
VALID = "valuenum IS NOT NULL AND ref_range_lower IS NOT NULL AND ref_range_upper > ref_range_lower"


def sql(cfg) -> str:
    return f"""
WITH top AS (
  SELECT itemid FROM {{hosp}}.labevents
  WHERE {VALID}
  GROUP BY itemid
  ORDER BY COUNT(*) DESC
  LIMIT {cfg.top_k_tests}
), l AS (
  SELECT le.subject_id, le.hadm_id, le.itemid, le.charttime, le.valuenum,
    (le.valuenum - le.ref_range_lower) / (le.ref_range_upper - le.ref_range_lower) AS r,
    UNIX_SECONDS(TIMESTAMP(le.charttime)) AS ts
  FROM {{hosp}}.labevents le
  WHERE le.itemid IN (SELECT itemid FROM top) AND le.{VALID.replace(' AND ', ' AND le.')}
), w AS (
  SELECT l.*,
    LAG(r, 1) OVER ({_W}) AS r1, LAG(r, 2) OVER ({_W}) AS r2, LAG(r, 3) OVER ({_W}) AS r3,
    LAG(ts, 1) OVER ({_W}) AS ts1, LAG(ts, 2) OVER ({_W}) AS ts2, LAG(ts, 3) OVER ({_W}) AS ts3,
    AVG(r) {_PREV10} AS r_mean10, STDDEV_SAMP(r) {_PREV10} AS r_std10,
    MIN(r) {_PREV10} AS r_min10, MAX(r) {_PREV10} AS r_max10,
    AVG(IF(r BETWEEN 0 AND 1, 1.0, 0.0)) {_PREV10} AS frac_normal10,
    COUNT(*) OVER (PARTITION BY subject_id, itemid ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING) AS n_24h,
    ROW_NUMBER() OVER ({_W}) - 1 AS n_prior
  FROM l
)
SELECT w.subject_id, w.itemid,
  IF(w.r BETWEEN 0 AND 1, 1, 0) AS label, w.r AS r_now,
  w.r1, w.r2, w.r3,
  (w.ts - w.ts1) / 3600.0 AS dt1, (w.ts - w.ts2) / 3600.0 AS dt2, (w.ts - w.ts3) / 3600.0 AS dt3,
  w.r_mean10, w.r_std10, w.r_min10, w.r_max10, w.frac_normal10, w.n_24h, w.n_prior,
  IF(w.hadm_id IS NULL, 0, 1) AS inpatient,
  IF(w.hadm_id IS NULL, NULL, (w.ts - UNIX_SECONDS(TIMESTAMP(a.admittime))) / 3600.0) AS hours_since_admit,
  p.anchor_age + EXTRACT(YEAR FROM w.charttime) - p.anchor_year AS age,
  IF(p.gender = 'F', 1, 0) AS female,
  EXTRACT(HOUR FROM w.charttime) AS hour
FROM w
JOIN {{hosp}}.patients p ON p.subject_id = w.subject_id
LEFT JOIN {{hosp}}.admissions a ON a.hadm_id = w.hadm_id
WHERE w.r1 IS NOT NULL AND w.ts - w.ts1 <= {int(cfg.max_gap_hours * 3600)}
"""


def items_sql(cfg) -> str:
    return f"""
WITH top AS (
  SELECT itemid, COUNT(*) AS n FROM {{hosp}}.labevents WHERE {VALID}
  GROUP BY itemid ORDER BY n DESC LIMIT {cfg.top_k_tests}
)
SELECT top.itemid, d.label, d.fluid, d.category, top.n
FROM top JOIN {{hosp}}.d_labitems d USING (itemid)
"""


FEATURES = ["r1", "r2", "r3", "r2_missing", "r3_missing", "dt1", "dt2", "dt3", "slope", "r1_normal", "r1_margin",
            "r_mean10", "r_std10", "r_min10", "r_max10", "frac_normal10", "n_24h", "n_prior", "inpatient",
            "hours_since_admit", "age", "female", "hour_sin", "hour_cos"]
RAW = ["subject_id", "itemid", "label", "r_now", "r1", "r2", "r3", "dt1", "dt2", "dt3", "r_mean10", "r_std10",
       "r_min10", "r_max10", "frac_normal10", "n_24h", "n_prior", "inpatient", "hours_since_admit", "age", "female",
       "hour"]


def transform(c: dict) -> np.ndarray:
    """dict of raw float64 columns (one chunk) -> float32 feature matrix (FEATURES order)."""
    clip = lambda v, lo, hi: np.clip(np.nan_to_num(v, nan=0.0), lo, hi)
    r1 = np.clip(c["r1"], -10, 10)
    r2m, r3m = np.isnan(c["r2"]), np.isnan(c["r3"])
    f = {
        "r1": r1, "r2": np.where(r2m, 0.5, np.clip(c["r2"], -10, 10)), "r3": np.where(r3m, 0.5, np.clip(c["r3"], -10, 10)),
        "r2_missing": r2m, "r3_missing": r3m,
        "dt1": np.log1p(clip(c["dt1"], 0, 1e4)),
        "dt2": np.where(r2m, 0, np.log1p(clip(c["dt2"], 0, 1e4))), "dt3": np.where(r3m, 0, np.log1p(clip(c["dt3"], 0, 1e4))),
        "slope": np.where(r2m, 0, clip((c["r1"] - c["r2"]) / np.maximum(c["dt2"] - c["dt1"], 0.25), -10, 10)),
        "r1_normal": (r1 >= 0) & (r1 <= 1), "r1_margin": np.clip(np.minimum(r1, 1 - r1), -5, 0.5),
        "r_mean10": clip(c["r_mean10"], -10, 10), "r_std10": clip(c["r_std10"], 0, 10),
        "r_min10": clip(c["r_min10"], -10, 10), "r_max10": clip(c["r_max10"], -10, 10),
        "frac_normal10": clip(c["frac_normal10"], 0, 1),
        "n_24h": np.log1p(clip(c["n_24h"], 0, 1000)), "n_prior": np.log1p(clip(c["n_prior"], 0, 1e5)),
        "inpatient": clip(c["inpatient"], 0, 1),
        "hours_since_admit": np.log1p(clip(c["hours_since_admit"], 0, 1e5)),
        "age": clip(c["age"], 0, 110) / 100, "female": clip(c["female"], 0, 1),
        "hour_sin": np.sin(2 * np.pi * np.nan_to_num(c["hour"]) / 24),
        "hour_cos": np.cos(2 * np.pi * np.nan_to_num(c["hour"]) / 24),
    }
    return np.stack([np.asarray(f[k], np.float32) for k in FEATURES], 1)


@dataclass
class Arrays:
    X: np.ndarray            # float16 [n, F]
    item: np.ndarray         # int16 index into items
    y: np.ndarray            # int8, 1 = normal
    r_now: np.ndarray        # float16, current relative value (evaluation only, never a feature)
    part: np.ndarray         # int8: 0 train, 1 val, 2 test
    items: np.ndarray        # itemid per index

    def idx(self, part: str) -> np.ndarray:
        return np.flatnonzero(self.part == {"train": 0, "val": 1, "test": 2}[part])


def split_of(subject_id: np.ndarray, cfg) -> np.ndarray:
    h = ((subject_id.astype(np.uint64) * np.uint64(2654435761) + np.uint64(cfg.seed)) % np.uint64(2 ** 32))
    u = h.astype(np.float64) / 2 ** 32
    a, b = cfg.split[0], cfg.split[0] + cfg.split[1]
    return np.where(u < a, 0, np.where(u < b, 1, 2)).astype(np.int8)


def load(paths, cfg, chunk: int = 2_000_000) -> Arrays:
    """Stream the Parquet parts into compact arrays (float16 features) without building a big DataFrame."""
    import pyarrow.parquet as pq
    n = sum(pq.ParquetFile(p).metadata.num_rows for p in paths)
    X = np.empty((n, len(FEATURES)), np.float16)
    item_raw = np.empty(n, np.int32)
    y = np.empty(n, np.int8)
    r_now = np.empty(n, np.float16)
    part = np.empty(n, np.int8)
    i = 0
    for p in paths:
        for b in pq.ParquetFile(p).iter_batches(batch_size=chunk, columns=RAW):
            c = {k: b.column(k).to_numpy(zero_copy_only=False).astype(np.float64) for k in RAW}
            k = len(c["label"])
            X[i:i + k] = transform(c)
            item_raw[i:i + k] = c["itemid"]
            y[i:i + k] = c["label"]
            r_now[i:i + k] = np.clip(c["r_now"], -60, 60)
            part[i:i + k] = split_of(c["subject_id"].astype(np.int64), cfg)
            i += k
    items, item = np.unique(item_raw, return_inverse=True)
    log.info("loaded %d rows, %d tests, %.2f GB in RAM, %.1f%% normal", n, len(items),
             (X.nbytes + y.nbytes + r_now.nbytes + part.nbytes + item.nbytes) / 1e9, 100 * y.mean() if n else 0)
    return Arrays(X=X, item=item.astype(np.int16), y=y, r_now=r_now, part=part, items=items)
