"""Equation (2) decisions for the rows of Table 3 at macro-F1 thresholds 0.02 to 0.08 (post hoc, ledgers only)."""
import json
from pathlib import Path

import numpy as np

LED = Path(__file__).resolve().parent.parent / "ledgers"
TAU = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08]


def metrics(name):
    acc, f1, truth = [], [], []
    for r in json.loads((LED / name).read_text(encoding="utf-8"))["folds"]:
        y = np.asarray(r["y_true"])
        p = np.asarray(r["y_pred"]) if "y_pred" in r else np.asarray(r["proba"]).argmax(1)
        acc.append(np.mean(y == p))
        scores = []
        for c in np.unique(y):  # present bins only
            tp = np.sum((y == c) & (p == c))
            scores.append(2 * tp / (np.sum(y == c) + np.sum(p == c)))
        f1.append(np.mean(scores))
        truth.append(y.tolist())
    return np.array(acc), np.array(f1), truth


def contrast(joint, audio, boot):
    j = [metrics(n) for n in joint]
    a = [metrics(n) for n in audio]
    assert all(x[2] == j[0][2] for x in j + a), "folds not aligned"
    d_acc = np.mean([x[0] for x in j], 0) - np.mean([x[0] for x in a], 0)
    d_f1 = np.mean([x[1] for x in j], 0) - np.mean([x[1] for x in a], 0)
    n = len(d_acc)
    idx = np.random.default_rng(boot).integers(0, n, (10000, n))
    lo, hi = np.percentile(d_acc[idx].mean(1), [2.5, 97.5])
    return 100 * d_acc.mean(), 100 * lo, 100 * hi, d_f1.mean()


lima_j = ["table3_joint.json"] + [f"lima_seed_s{k}_joint_taskA_joint.json" for k in range(1, 5)]
lima_a = ["table3_audio.json"] + [f"lima_seed_s{k}_audio_encoder_audio.json" for k in range(1, 5)]
child = lambda arm: [f"child42_{arm}.json"] + [f"child42_{arm}_s{k}.json" for k in range(1, 5)]
akus = lambda arm: [f"akustik_{arm}_s{k}.json" for k in range(5)]
ROWS = [  # label, joint ledgers, audio ledgers, bootstrap seed of the published interval, seed pairs
    ("Folder split, one seed (locked)", ["table3_joint.json"], ["table3_audio.json"], 20261330, None),
    ("Folder split, stem-free audio", ["table3_joint.json"], ["stemfree_audio_s0.json"], 20261330,
     [(["table3_joint.json"], [f"stemfree_audio_s{k}.json"]) for k in range(3)]),
    ("Folder split, five-seed mean", lima_j, lima_a, 20261340, "match"),
    ("42 child groups, five-seed mean", child("joint"), child("audio"), 20261311, "match"),
    ("Added WavLM input, five-seed mean", akus("joint"), akus("audio"), 20261340, "match"),
]

for label, joint, audio, boot, seeds in ROWS:
    d, lo, hi, f1 = contrast(joint, audio, boot)
    pairs = [(joint, audio)] if seeds is None else (
        [([j], [a]) for j, a in zip(joint, audio)] if seeds == "match" else seeds)
    per = [contrast(j, a, boot) for j, a in pairs]
    print(f"{label}: acc {d:+.2f} [{lo:+.2f}, {hi:+.2f}] f1 {f1:+.5f}")
    print("   mean :", " ".join(f"{t:.2f}={'P' if lo > 0 and f1 >= t else 'F'}" for t in TAU))
    print("   seeds:", " ".join(f"{t:.2f}={sum(l > 0 and g >= t for _, l, _, g in per)}/{len(per)}" for t in TAU))
    print("   acc gain per seed:", [round(x[0], 2) for x in per], "f1:", [round(float(x[3]), 4) for x in per])
