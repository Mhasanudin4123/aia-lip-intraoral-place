"""Rescore the primary joint-minus-audio contrast without flagged clips (post hoc, no retraining).

Flags come from the private identity manifest: conflicting phoneme names across
copies, more than one speaker code, or a production flag of False (mispronounced).
Only counts and scores are printed.
"""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
INASS = Path(r"<PROJECT_ROOT>/P1_Inass")
rows = {r["sha256"]: r for r in csv.DictReader(open(INASS / "manifest" / "manifest_internal.csv", encoding="utf-8-sig"))}
z = np.load(INASS / "p0_output" / "features_mouth_roi_intraoral_50hz_loso51.npz", allow_pickle=True)
sha, spk = z["sha256"].astype(str), z["speakers"].astype(str)


def folds(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))["folds"]


audio = folds("hasil/cmvn_dalam/taskA_50/encoder_audio.json")
joint = folds("hasil/reset_pelacak/utama50/mask_utama_audio_tetap/taskA_joint.json")
names = sorted(s for s in set(spk) if "terapis" not in s.lower())

kinds = {
    "conflicting phoneme names": lambda r: bool(r["phoneme_conflict"]),
    "more than one speaker code": lambda r: r["identity_ambiguous"] in ("True", "1"),
    "mispronounced": lambda r: r["production_flag"] == "False",
}
cohort = [rows[s] for s, f in zip(sha, spk) if "terapis" not in f.lower()]
for name, test in kinds.items():
    print(f"{name}: {sum(map(test, cohort))}")


def macro_f1(y, p):
    out = []
    for c in np.unique(y):
        tp = np.sum((y == c) & (p == c))
        out.append(2 * tp / (np.sum(y == c) + np.sum(p == c)))
    return float(np.mean(out))


acc_a, acc_j, f1_d, kept = [], [], [], 0
for k, (a, j) in enumerate(zip(audio, joint)):
    idx = np.flatnonzero(spk == (a.get("test_speaker") or names[k]))
    y = np.array(a["y_true"])
    assert len(idx) == len(y) and np.array_equal(y, np.array(j["y_true"]))
    m = np.array([not any(t(rows[sha[i]]) for t in kinds.values()) for i in idx])
    kept += int(m.sum())
    if not m.any():
        continue
    pa, pj, y = np.argmax(a["proba"], 1)[m], np.argmax(j["proba"], 1)[m], y[m]
    acc_a.append(np.mean(pa == y))
    acc_j.append(np.mean(pj == y))
    f1_d.append(macro_f1(y, pj) - macro_f1(y, pa))

acc_a, acc_j, f1_d = map(np.asarray, (acc_a, acc_j, f1_d))
draw = np.random.default_rng(20261330).integers(0, len(acc_a), (10000, len(acc_a)))
d = acc_j - acc_a
print(f"kept clips {kept}, folds {len(d)}")
print(f"audio {acc_a.mean()*100:.2f} joint {acc_j.mean()*100:.2f}")
lo, hi = np.percentile(d[draw].mean(1), [2.5, 97.5]) * 100
print(f"accuracy {d.mean()*100:+.2f} [{lo:+.2f}, {hi:+.2f}] d={d.mean()/d.std(ddof=1):+.2f} p={wilcoxon(acc_j, acc_a).pvalue:.3f}")
lo, hi = np.percentile(f1_d[draw].mean(1), [2.5, 97.5])
print(f"macro-F1 {f1_d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
