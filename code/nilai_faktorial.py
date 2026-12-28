"""Recompute Supplementary Table S31 from ledgers/factorial_*.json. Needs numpy and scipy."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

LEDGERS = Path(__file__).resolve().parent.parent / "ledgers"


def metrics(row):
    y = np.asarray(row["y_true"])
    p = np.asarray(row["y_pred"]) if "y_pred" in row else np.asarray(row["proba"]).argmax(1)
    f1 = []
    for c in np.unique(y):  # macro-F1 over the place bins present in the held-out speaker
        tp = np.sum((y == c) & (p == c))
        f1.append(2 * tp / max(np.sum(y == c) + np.sum(p == c), 1))
    return np.mean(y == p), np.mean(f1)


for split, n in (("folder50", 50), ("anak42", 42)):
    data = {}
    for arm in ("joint_bn", "joint_gn", "audio_bn", "audio_gn", "audio_free"):
        data[arm] = np.array([[metrics(r) for r in json.loads(
            (LEDGERS / f"factorial_{split}_{arm}_s{k}.json").read_text())["folds"]] for k in range(5)])
        assert data[arm].shape == (5, n, 2)
    idx = np.random.default_rng(20261360).integers(0, n, (10000, n))
    for norm in ("bn", "gn"):
        for control, audio in (("stem", f"audio_{norm}"), ("free", "audio_free")):
            j, a = data[f"joint_{norm}"], data[audio]  # seed x fold x (accuracy, macro-F1)
            passes = []
            for x in [j.mean(0) - a.mean(0), *(j - a)]:
                lo, hi = np.percentile(x[:, 0][idx].mean(1), [2.5, 97.5])
                passes.append(bool(lo > 0 and x[:, 1].mean() >= 0.05))
                if len(passes) == 1:
                    head = (f"{split:8s} {norm} {control:4s} acc {x[:, 0].mean() * 100:+.2f} "
                            f"[{lo * 100:+.2f},{hi * 100:+.2f}] f1 {x[:, 1].mean():+.4f} "
                            f"p={wilcoxon(x[:, 0]).pvalue:.2g}")
            print(head, f"eq2={passes[0]} seeds={sum(passes[1:])}/5")
