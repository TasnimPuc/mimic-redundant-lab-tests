"""'Could this test have been skipped?' -> operating points where predicted-normal is reliable.

For a target precision q (e.g. 98%: at most 2 of 100 skipped tests would have been abnormal), the threshold is
chosen on VALIDATION and then applied to the untouched TEST set. Reported per operating point:
  coverage          share of all repeat tests that would be skipped
  precision         share of skipped tests that really were normal
  abnormal_missed   share of all abnormal results that would have been skipped
  marked_missed     share of skipped tests far outside the range (> 50% of the range width beyond a limit)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import binary, bootstrap_ci, suppress  # noqa: F401


def threshold_for_precision(y, p, q) -> float:
    o = np.argsort(-p, kind="stable")
    prec = np.cumsum(y[o]) / np.arange(1, len(y) + 1)
    ok = np.flatnonzero(prec >= q)
    return float(p[o][ok.max()]) if len(ok) else float("inf")


def operating(y, p, r_now, thr) -> dict:
    s = p >= thr
    ab = y == 0
    marked = (r_now < -0.5) | (r_now > 1.5)
    return dict(threshold=thr, coverage=float(s.mean()), precision=float(y[s].mean()) if s.any() else np.nan,
                abnormal_missed=float((s & ab).sum() / max(ab.sum(), 1)),
                marked_missed=float((s & marked).sum() / max(s.sum(), 1)), skipped=int(s.sum()))


def results(a, scores_val: dict, scores_test: dict, rules_test: dict, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    va, te = a.idx("val"), a.idx("test")
    yv, yt, rt = a.y[va], a.y[te], a.r_now[te].astype(np.float32)
    disc, ops = [], []
    for name, pt in scores_test.items():
        r = dict(model=name, **binary(yt, pt))
        lo, hi = bootstrap_ci(yt, pt, n=cfg.n_boot, seed=cfg.seed)
        r["auroc_95ci"] = f"{lo:.4f}–{hi:.4f}" if lo == lo else "–"
        disc.append(r)
        for q in cfg.target_precisions:
            thr = threshold_for_precision(yv, scores_val[name], q)
            ops.append(dict(model=name, target_precision=q, **operating(yt, pt, rt, thr)))
    for name, flag in rules_test.items():
        ops.append(dict(model=name, target_precision=np.nan, **operating(yt, flag.astype(float), rt, 0.5)))
    d = pd.DataFrame(disc)[["model", "n", "n_pos", "prevalence", "auroc", "auroc_95ci", "auprc", "brier", "ece"]]
    ops = pd.DataFrame(ops)
    few = (ops.skipped > 0) & (ops.skipped < 10)          # rates from < 10 tests are not published
    ops.loc[few, ["coverage", "precision", "abnormal_missed", "marked_missed"]] = np.nan
    return d.rename(columns={"n_pos": "normal", "prevalence": "normal_rate"}), ops


def per_test(a, p_test, thr, names: pd.DataFrame) -> pd.DataFrame:
    te = a.idx("test")
    df = pd.DataFrame({"itemid": a.items[a.item[te]], "y": a.y[te], "s": p_test >= thr,
                       "marked": (a.r_now[te] < -0.5) | (a.r_now[te] > 1.5)})
    g = df.groupby("itemid").agg(n=("y", "size"), normal_rate=("y", "mean"), coverage=("s", "mean"))
    sk = df[df.s].groupby("itemid").agg(skipped=("y", "size"), precision=("y", "mean"), marked_missed=("marked", "mean"))
    g = g.join(sk).reset_index()
    few = g.skipped.fillna(0) < 10                          # rates from < 10 tests are not published
    g.loc[few, ["precision", "marked_missed"]] = np.nan
    if names is not None and len(names):
        g = g.merge(names[["itemid", "label", "fluid"]], on="itemid", how="left")
        g["test"] = g.label.fillna("") + " (" + g.fluid.fillna("") + ")"
    else:
        g["test"] = g.itemid.astype(str)
    g = g[["test", "itemid", "n", "normal_rate", "coverage", "precision", "marked_missed"]]
    return suppress(g.sort_values("coverage", ascending=False), ("n",))


def plot_tradeoff(curves: dict, rules: dict, path):
    """Coverage (tests skipped) vs precision (skipped that were normal), test set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for name, (y, p) in curves.items():
        o = np.argsort(-p, kind="stable")
        k = np.unique(np.linspace(1, len(y), 400).astype(int))
        prec = np.cumsum(y[o])[k - 1] / k
        ax.plot(k / len(y), prec, label=name)
    for name, (y, f) in rules.items():
        ax.scatter([f.mean()], [y[f].mean()], marker="x", s=60, label=name, zorder=5)
    ax.set(xlabel="share of repeat tests skipped (coverage)", ylabel="skipped tests that were normal (precision)",
           title="How many tests could be skipped, and how safely", ylim=(0.5, 1.0))
    ax.grid(alpha=.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_test(pt: pd.DataFrame, path, q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not len(pt):
        return
    d = pt.sort_values("coverage")
    fig, ax = plt.subplots(figsize=(7, 0.28 * len(d) + 1.2))
    ax.barh(d.test, d.coverage * 100, color="#4C78A8")
    ax.set(xlabel=f"% of repeat tests skippable at {q:.0%} precision (test set)", title="By lab test")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(alpha=.3, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
