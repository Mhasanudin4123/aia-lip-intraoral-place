"""Recompute Supplementary Table S35(a) from ledgers/symmetric_*.json. Needs numpy only."""
import json
from pathlib import Path

import numpy as np

LEDGERS = Path(__file__).resolve().parent.parent / "ledgers"


def metrics(row):
    y, p = np.asarray(row["y_true"]), np.asarray(row["y_pred"])
    f1 = []
    for c in np.unique(y):  # macro-F1 over the place bins present in the held-out speaker
        tp = np.sum((y == c) & (p == c))
        f1.append(2 * tp / max(np.sum(y == c) + np.sum(p == c), 1))
    return np.mean(y == p), np.mean(f1)


data = {a: np.array([[metrics(r) for r in json.loads((LEDGERS / f"symmetric_{a}_s{k}.json").read_text())["folds"]]
                     for k in range(5)]) for a in ("joint_bn", "audio_bn", "audio_free")}
idx = np.random.default_rng(20261380).integers(0, 50, (10000, 50))
for audio in ("audio_bn", "audio_free"):
    for label, x in (("five-seed mean", data["joint_bn"].mean(0) - data[audio].mean(0)),
                     ("first seed", data["joint_bn"][0] - data[audio][0])):
        a, f = (np.percentile(x[:, i][idx].mean(1), [2.5, 97.5]) for i in (0, 1))
        print(f"joint - {audio:10s} {label:14s} acc {x[:, 0].mean() * 100:+.2f} [{a[0] * 100:+.2f},{a[1] * 100:+.2f}] "
              f"f1 {x[:, 1].mean():+.3f} [{f[0]:+.3f},{f[1]:+.3f}] eq2={bool(a[0] > 0 and x[:, 1].mean() >= 0.05)}")
