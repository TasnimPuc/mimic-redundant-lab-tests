"""BigQuery (full MIMIC-IV labevents) -> compact arrays -> rule baselines -> XGBoost -> item-embedding MLP ->
'skip-safely' operating points -> per-test table -> report + .pth (bucket only)."""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import data, evaluate, models
from .bq import BigQuerySource, materialize, read
from .config import Config
from .metrics import md, plot_calibration, plot_roc_pr
from .trainer import history

log = logging.getLogger("labs")


def run(cfg: Config, source=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("google", "urllib3", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for sub in ("figures", "model", "report", "tables"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    from .store import make_store
    store = make_store(cfg)
    src = source or BigQuerySource(cfg, store, cfg.datasets())
    device = torch.device(cfg.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    log.info("device: %s | bucket: %s", device, store.uri())

    # %% Build the dataset in BigQuery | Full `labevents`: the most frequent tests, each result with its previous results of the same test (window functions run inside BigQuery). Exported once as Parquet to your bucket; re-runs skip BigQuery.
    # show: names
    paths = materialize(src, store, "lab_pairs", data.sql(cfg), cfg.cache_dir)
    names = read(materialize(src, store, "lab_items", data.items_sql(cfg), cfg.cache_dir))

    # %% Load into compact arrays | Streams the Parquet parts into float16 arrays (~2 bytes per value). Split by patient 80/10/10.
    # show: split_tab
    a = data.load(paths, cfg)
    split_tab = pd.DataFrame([dict(part=p, results=len(a.idx(p)), normal_rate=float(a.y[a.idx(p)].mean()))
                              for p in ("train", "val", "test")])
    fp = hashlib.sha1(json.dumps([len(a.y), int(a.y.sum()), a.items.tolist(), cfg.seed]).encode()).hexdigest()[:8]
    key = lambda name: f"ckpt/{cfg.run_name}-{fp}/{name}"
    va, te = a.idx("val"), a.idx("test")

    # %% Rule baselines | What a clinician could do without a model: skip if the last result was normal, or if the last three were all normal.
    # show: pd.DataFrame({k: [v.mean()] for k, v in rules_test.items()}, index=["share flagged (test)"])
    F = {k: i for i, k in enumerate(data.FEATURES)}

    def rules(idx):
        X = a.X[idx].astype(np.float32)
        n = lambda c: (X[:, F[c]] >= 0) & (X[:, F[c]] <= 1)
        last3 = n("r1") & n("r2") & n("r3") & (X[:, F["r2_missing"]] == 0) & (X[:, F["r3_missing"]] == 0)
        return {"Rule: last result normal": n("r1"), "Rule: last 3 results normal": last3}
    rules_test = rules(te)
    scores_val, scores_test = {}, {}

    # %% XGBoost on the full training set (GPU, resumable) | Built from an iterator so the whole training set fits; the booster is checkpointed to the bucket every few rounds.
    # show: pd.Series({"boosting rounds": xgb_model.num_boosted_rounds() if xgb_model is not None else 0})
    xgb_model = None
    if cfg.run_xgb:
        xgb_model = models.train_xgb(cfg, a, store, key("xgb"), device)
        scores_val["XGBoost"] = models.predict_xgb(xgb_model, a, va, device)
        scores_test["XGBoost"] = models.predict_xgb(xgb_model, a, te, device)

    # %% Item-embedding MLP (resumable mid-epoch) | Features stay on the GPU as float16. Model, optimizer, scheduler and the position inside the epoch are saved every few minutes.
    # show: history(st, "val_auroc")
    T = models.tensors(a, device, cfg.data_on_gpu and device.type == "cuda")
    mlp, st = models.train_mlp(cfg, a, T, device, store, key("mlp"))
    scores_val["MLP (item embedding)"] = models.predict(mlp, T, va, device)
    scores_test["MLP (item embedding)"] = models.predict(mlp, T, te, device)
    del T
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # %% Evaluate | Discrimination for "next result is normal" and operating points: thresholds chosen on validation for a target precision, applied to test.
    # show: disc
    # show: ops
    disc, ops = evaluate.results(a, scores_val, scores_test, rules_test, cfg)
    disc.to_csv(out / "tables" / "discrimination.csv", index=False)
    ops.to_csv(out / "tables" / "operating_points.csv", index=False)
    yt = a.y[te]
    curves = {k: (yt, v) for k, v in scores_test.items()}
    plot_roc_pr(curves, out / "figures" / "roc_pr.png", "normal")
    plot_calibration(curves, out / "figures" / "calibration.png")
    evaluate.plot_tradeoff(curves, {k: (yt, v) for k, v in rules_test.items()}, out / "figures" / "tradeoff.png")

    # %% Which tests are most often redundant? | Best model at the main precision target, by lab test (test set).
    # show: per_test
    best = disc.sort_values("auroc", ascending=False).model.iloc[0]
    thr = evaluate.threshold_for_precision(a.y[va], scores_val[best], cfg.main_precision)
    per_test = evaluate.per_test(a, scores_test[best], thr, names)
    per_test.to_csv(out / "tables" / "per_test.csv", index=False)
    evaluate.plot_per_test(per_test, out / "figures" / "per_test.png", cfg.main_precision)

    # %% Export + report | `.pth` / XGBoost model go to /kaggle/working and your private bucket only (PhysioNet DUA). The report has aggregate numbers only.
    # show: pd.Series(summary["models"])
    md_dir = out / "model"
    torch.save({"state_dict": mlp.state_dict(), "features": data.FEATURES, "itemids": a.items.tolist(),
                "emb_dim": cfg.emb_dim, "hidden": list(cfg.hidden), "dropout": cfg.dropout,
                "label": "current result within reference range",
                "thresholds": {str(q): evaluate.threshold_for_precision(a.y[va], scores_val["MLP (item embedding)"], q)
                               for q in cfg.target_precisions}}, md_dir / "lab_mlp.pth")
    files = ["lab_mlp.pth"]
    if xgb_model is not None:
        xgb_model.save_model(str(md_dir / "lab_xgb.ubj"))
        files.append("lab_xgb.ubj")
    summary = dict(rows=len(a.y), tests=len(a.items), normal_rate=float(a.y.mean()), split=split_tab.to_dict("records"),
                   best_model=best, main_precision=cfg.main_precision, mlp_best_epoch=st.best_epoch,
                   discrimination=disc.to_dict("records"), operating=ops.to_dict("records"),
                   runtime_min=round((time.time() - t0) / 60, 1), config=cfg.to_dict(),
                   models={f: str(md_dir / f) for f in files})
    (out / "metrics.json").write_text(json.dumps(summary, indent=1, default=float))
    from .report import build as build_report
    build_report(out, disc, ops, per_test, summary)
    store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
    store.put_dir(md_dir, f"runs/{cfg.run_name}/model")
    log.info("DONE in %.1f min", summary["runtime_min"])
    return summary
