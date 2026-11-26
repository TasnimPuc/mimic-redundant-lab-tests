"""End-to-end on synthetic MIMIC-IV-shaped tables: the real BigQuery SQL runs on DuckDB (via sqlglot), then the
full pipeline (rules, XGBoost, MLP with resume, evaluation, report) runs on CPU."""
import duckdb
import numpy as np
import pandas as pd

from src import data
from src.bq import DuckDBSource
from src.config import Config
from src.store import LocalStore

ITEMS = {50912: ("Creatinine", 0.5, 1.2), 51222: ("Hemoglobin", 12.0, 16.0), 50971: ("Potassium", 3.3, 5.1),
         50983: ("Sodium", 133.0, 145.0), 51265: ("Platelet Count", 150.0, 440.0), 51301: ("White Blood Cells", 4.0, 11.0),
         99999: ("Rare test", 1.0, 2.0)}


def _tables(n_sub=260, seed=0):
    r = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_sub + 1):
        sick = r.random() < 0.4
        t0 = pd.Timestamp("2150-01-01") + pd.Timedelta(days=int(r.integers(0, 300)))
        for it, (_, lo, hi) in ITEMS.items():
            k = 2 if it == 99999 else int(r.integers(6, 16))
            z = 0.5 + (0.9 if sick else 0.0) * r.normal()
            for j in range(k):
                z = 0.5 + 0.8 * (z - 0.5) + r.normal(0, 0.25)
                t = t0 + pd.Timedelta(hours=float(j * r.uniform(6, 30)))
                rows.append((s, (s * 10 + 1) if j < k - 2 else None, it, t, lo + z * (hi - lo), lo, hi))
    le = pd.DataFrame(rows, columns=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "ref_range_lower",
                                     "ref_range_upper"])
    le["flag"] = np.where((le.valuenum < le.ref_range_lower) | (le.valuenum > le.ref_range_upper), "abnormal", None)
    le.loc[le.sample(frac=.01, random_state=1).index, "valuenum"] = None              # text-only results
    pts = pd.DataFrame({"subject_id": np.arange(1, n_sub + 1), "gender": r.choice(["F", "M"], n_sub),
                        "anchor_age": r.integers(20, 90, n_sub), "anchor_year": 2150})
    adm = pd.DataFrame({"hadm_id": np.arange(1, n_sub + 1) * 10 + 1, "subject_id": np.arange(1, n_sub + 1),
                        "admittime": pd.Timestamp("2149-12-31")})
    dl = pd.DataFrame({"itemid": list(ITEMS), "label": [v[0] for v in ITEMS.values()], "fluid": "Blood",
                       "category": "Chemistry"})
    return {"labevents": le, "patients": pts, "admissions": adm, "d_labitems": dl}


def _source(store):
    con = duckdb.connect()
    con.execute("CREATE SCHEMA hosp")
    for name, df in _tables().items():
        con.register("tmp_df", df)
        con.execute(f"CREATE TABLE hosp.{name} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    return DuckDBSource(con, {"hosp": "hosp"}, store)


def _cfg(tmp, work="o", **kw):
    base = dict(work_dir=str(tmp / work), cache_dir=str(tmp / f"cache_{work}"), local_store=str(tmp / "bucket"),
                top_k_tests=6, epochs=2, batch_size=512, xgb_rounds=30, xgb_save_every=10, n_boot=10,
                val_monitor_rows=5000, device="cpu")
    base.update(kw)
    return Config(**base)


def test_sql_features(tmp_path):
    cfg = _cfg(tmp_path)
    src = _source(LocalStore(cfg.local_store, cfg.gcs_prefix))
    df = src.df(data.sql(cfg))
    assert 99999 not in set(df.itemid)                                    # only the top-k tests
    assert df.r1.notna().all() and (df.dt1 > 0).all() and (df.dt1 <= cfg.max_gap_hours).all()
    assert set(df.label) == {0, 1} and ((df.r_now.between(0, 1)) == (df.label == 1)).all()
    assert (df.n_prior >= 1).all() and df.r2.isna().any()                 # first repeat has no r2
    one = df[(df.subject_id == 1) & (df.itemid == 50912)].sort_values("n_prior")
    assert np.allclose(one.r1.iloc[1:].to_numpy(), one.r_now.iloc[:-1].to_numpy())   # lag really is the previous result
    assert ((df.inpatient == 0) == df.hours_since_admit.isna()).all()
    X = data.transform({k: df[k].to_numpy(float) for k in data.RAW})
    assert X.shape == (len(df), len(data.FEATURES)) and np.isfinite(X).all()


def test_pipeline_and_resume(tmp_path):
    from src.pipeline import run
    cfg = _cfg(tmp_path)
    s = run(cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    models = {r["model"] for r in s["discrimination"]}
    assert models == {"XGBoost", "MLP (item embedding)"}
    assert max(r["auroc"] for r in s["discrimination"]) > 0.7
    rep = (tmp_path / "o" / "report" / "REPORT.md").read_text()
    assert "How many tests could be skipped" in rep and (tmp_path / "o" / "model" / "lab_mlp.pth").exists()
    cfg2 = _cfg(tmp_path, "o2")                                            # new session, same bucket
    s2 = run(cfg2, source=_source(LocalStore(cfg2.local_store, cfg2.gcs_prefix)))
    a = pd.DataFrame(s["discrimination"]).set_index("model").auroc
    b = pd.DataFrame(s2["discrimination"]).set_index("model").auroc
    assert np.allclose(a, b.loc[a.index])


def test_xgb_resumes_from_partial_checkpoint(tmp_path):
    from pathlib import Path
    from src import models
    from src.bq import materialize
    cfg = _cfg(tmp_path, xgb_rounds=20, xgb_save_every=5)
    store = LocalStore(cfg.local_store, cfg.gcs_prefix)
    a = data.load(materialize(_source(store), store, "lab_pairs", data.sql(cfg), cfg.cache_dir), cfg)
    import torch
    b1 = models.train_xgb(cfg, a, store, "ck/xgb", torch.device("cpu"))
    (Path(cfg.work_dir) / "ckpt" / "xgb" / "DONE").unlink()
    store.root.joinpath("ck/xgb/DONE").unlink()
    keep = max(1, b1.num_boosted_rounds() // 2)
    b1[:keep].save_model(str(Path(cfg.work_dir) / "ckpt" / "xgb" / "model.ubj"))   # pretend the session stopped here
    b2 = models.train_xgb(cfg, a, None, "ck/xgb", torch.device("cpu"))
    assert b2.num_boosted_rounds() >= keep


def test_notebook_steps(tmp_path):
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    from nbsteps import exec_steps
    cfg = _cfg(tmp_path, run_xgb=False)
    ns = exec_steps(root / "src" / "pipeline.py", cfg, source=_source(LocalStore(cfg.local_store, cfg.gcs_prefix)))
    assert ns["result"]["rows"] > 1000
