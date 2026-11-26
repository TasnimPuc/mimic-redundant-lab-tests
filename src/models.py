"""Item-embedding MLP (PyTorch, resumable mid-epoch) and XGBoost on the full training set (GPU, resumable)."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .trainer import Checkpointer, TensorBatches, cosine_warmup, fit

log = logging.getLogger(__name__)


class LabNet(nn.Module):
    def __init__(self, n_items, n_feat, emb=16, hidden=(256, 256, 128), dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_items, emb)
        layers, d = [], n_feat + emb
        for h in hidden:
            layers += [nn.Linear(d, h), nn.SiLU(), nn.Dropout(dropout)]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, x, item):
        return self.mlp(torch.cat([x.float(), self.emb(item.long())], -1)).squeeze(-1)


def tensors(a, device, on_gpu: bool) -> dict:
    tgt = torch.device(device) if on_gpu else torch.device("cpu")
    return {"x": torch.from_numpy(a.X).to(tgt), "item": torch.from_numpy(a.item).to(tgt),
            "y": torch.from_numpy(a.y).to(tgt)}


@torch.no_grad()
def predict(model, T: dict, idx, device, bs: int = 262_144) -> np.ndarray:
    model.eval()
    out = []
    idx = np.asarray(idx)
    for s in range(0, len(idx), bs):
        i = torch.from_numpy(idx[s:s + bs]).to(T["x"].device)
        out.append(torch.sigmoid(model(T["x"][i].to(device), T["item"][i].to(device))).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def train_mlp(cfg, a, T, device, store, key):
    torch.manual_seed(cfg.seed)
    model = LabNet(len(a.items), a.X.shape[1], cfg.emb_dim, cfg.hidden, cfg.dropout).to(device)
    tr, va = a.idx("train"), a.idx("val")
    mon = np.sort(np.random.default_rng(cfg.seed).choice(va, min(len(va), cfg.val_monitor_rows), replace=False))
    batches = TensorBatches({}, cfg.batch_size, cfg.seed, device, index=tr, tensors=T)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    sched = cosine_warmup(opt, cfg.epochs * len(batches))

    def loss_fn(m, b):
        return F.binary_cross_entropy_with_logits(m(b["x"], b["item"]), b["y"].float())

    def evaluate(m):
        p = predict(m, T, mon, device)
        y = a.y[mon]
        return {"val_auroc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan"),
                "val_logloss": float(F.binary_cross_entropy(torch.tensor(p).clamp(1e-6, 1 - 1e-6), torch.tensor(y).float()))}
    return fit(model, opt, epochs=cfg.epochs, batches=batches, loss_fn=loss_fn, evaluate=evaluate, sched=sched,
               ckpt=Checkpointer(store, key, f"{cfg.work_dir}/ckpt/mlp"), metric="val_auroc", patience=cfg.patience,
               ckpt_every_min=cfg.ckpt_every_min, log_every=1000)


# ----------------------------------------------------------------------------- XGBoost
def _xgb_X(a, idx, s=0, e=None):
    i = idx[s:e]
    return np.concatenate([a.X[i].astype(np.float32), a.item[i, None].astype(np.float32)], 1)


def train_xgb(cfg, a, store, key, device):
    """Full training set through an iterator (QuantileDMatrix), checkpoint every `xgb_save_every` rounds."""
    import xgboost as xgb
    local = Path(cfg.work_dir) / "ckpt" / "xgb"
    local.mkdir(parents=True, exist_ok=True)
    f, done_f = local / "model.ubj", local / "DONE"
    if not f.exists() and store is not None:
        store.get(f"{key}/model.ubj", f)
        store.get(f"{key}/DONE", done_f)
    booster = xgb.Booster(model_file=str(f)) if f.exists() else None
    done = booster.num_boosted_rounds() if booster is not None else 0
    if done_f.exists():
        log.info("[xgb] finished model found in bucket (%d rounds)", done)
        return booster
    if done:
        log.info("[xgb] RESUME from bucket checkpoint: %d of %d rounds done", done, cfg.xgb_rounds)
    tr, va = a.idx("train"), a.idx("val")
    chunk = 2_000_000

    class It(xgb.DataIter):
        def __init__(self):
            self.k = 0
            super().__init__()

        def next(self, input_data):
            if self.k * chunk >= len(tr):
                return False
            s = self.k * chunk
            input_data(data=_xgb_X(a, tr, s, s + chunk), label=a.y[tr[s:s + chunk]].astype(np.float32))
            self.k += 1
            return True

        def reset(self):
            self.k = 0

    dtr = xgb.QuantileDMatrix(It(), max_bin=256)
    mon = np.sort(np.random.default_rng(cfg.seed).choice(va, min(len(va), cfg.val_monitor_rows), replace=False))
    dva = xgb.QuantileDMatrix(_xgb_X(a, mon), label=a.y[mon].astype(np.float32), ref=dtr)
    params = dict(objective="binary:logistic", eval_metric="auc", tree_method="hist", max_depth=cfg.xgb_depth,
                  eta=cfg.xgb_lr, subsample=0.8, colsample_bytree=0.8, min_child_weight=50, seed=cfg.seed,
                  device="cuda" if device.type == "cuda" else "cpu")

    class Save(xgb.callback.TrainingCallback):
        def __init__(self):
            self.t = time.time()
            super().__init__()

        def after_iteration(self, model, epoch, evals_log):
            n = model.num_boosted_rounds()
            if n % cfg.xgb_save_every == 0 or time.time() - self.t > cfg.ckpt_every_min * 60:
                model.save_model(str(f))
                if store is not None:
                    store.put(f, f"{key}/model.ubj")
                self.t = time.time()
                log.info("[xgb] %d rounds, val AUROC %.4f, checkpoint saved", n, evals_log["val"]["auc"][-1])
            return False

    booster = xgb.train(params, dtr, num_boost_round=max(cfg.xgb_rounds - done, 0), evals=[(dva, "val")],
                        xgb_model=booster, early_stopping_rounds=50, callbacks=[Save()], verbose_eval=False)
    if getattr(booster, "best_iteration", None) is not None:
        booster = booster[: booster.best_iteration + 1]
    booster.save_model(str(f))
    done_f.write_text("done")
    if store is not None:
        store.put(f, f"{key}/model.ubj")
        store.put(done_f, f"{key}/DONE")
    del dtr, dva
    return booster


def predict_xgb(booster, a, idx, device) -> np.ndarray:
    import xgboost as xgb
    out = []
    for s in range(0, len(idx), 2_000_000):
        out.append(booster.inplace_predict(_xgb_X(a, idx, s, s + 2_000_000)))
    return np.concatenate(out) if out else np.zeros(0)
