"""Primary configuration with symmetric feature normalization, five seeds. Post hoc, protocol locked first.

One mean and SD per channel, pooled over all inner-training frames of the fold, is applied to
training, validation, and test clips. Everything else is the primary configuration
(50 folders, BatchNorm2d, same folds, inner splits, seeds, and Equation (2)).

  python latih_simetris.py --lock    # write the protocol and check the normalization
  python latih_simetris.py           # train (resumable), then score
  python latih_simetris.py --score

The ledgers in ledgers/symmetric_*.json are de-identified (no folder names).
Training needs the restricted recordings and private modules.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import torch

import latih_faktorial as F

base = F.base
OUT = F.HASIL / "simetris_20261228"
LOCK = OUT / "protokol_terkunci.json"
ARMS = ("joint_bn", "audio_bn", "audio_free")  # primary joint and audio arms, then the stem-free control
BOOT, N_BOOT = 20261380, 10000


def pooled(arr, lengths, fit_idx, apply_idx):
    out = np.array(arr, copy=True, dtype=np.float32)
    block = np.concatenate([out[i, : lengths[i]] for i in fit_idx], axis=0)
    mu, sd = block.mean(0), np.maximum(block.std(0), 1e-6)
    for i in apply_idx:
        out[i, : lengths[i]] = (out[i, : lengths[i]] - mu) / sd
    return out


def normalize_symmetric(mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx):
    del speakers, test_idx
    ac = acoustic if mode == "mouth" else pooled(acoustic, lengths, tr_idx, apply_idx)
    fo = formants if mode == "mouth" else pooled(formants, lengths, tr_idx, apply_idx)
    io = intra if mode == "audio" else pooled(intra, lengths, tr_idx, apply_idx)
    return ac, fo, io


def setup() -> dict:
    F.L.inner.patch_cmvn()
    cohort = F.L.install_cohort()
    base.normalize = normalize_symmetric
    return cohort


def lock(cohort: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if LOCK.is_file():
        print("protokol sudah terkunci", LOCK)
        return
    speakers, lengths = F.groups("folder50", cohort), cohort["lengths"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    spk = [s for s in unique if s != base.THERAPIST_NAME][0]
    te = np.flatnonzero(speakers == spk)
    pool = np.flatnonzero((speakers != spk) & (speakers != base.THERAPIST_NAME))
    tr, va = base.split_inner(pool, speakers, 0.2, base.SEED0 + unique.index(spk))
    ac, _, _ = base.normalize("joint", cohort["acoustic"], cohort["formants"], cohort["intra"], lengths,
                              speakers, tr, te, np.concatenate([tr, va, te]))
    stats = {}
    for name, idx in (("inner_training", tr), ("test", te)):
        block = np.concatenate([ac[i, : lengths[i]] for i in idx], axis=0)
        stats[name] = {"abs_mean_max": float(np.abs(block.mean(0)).max()), "sd_median": float(np.median(block.std(0)))}
    assert stats["inner_training"]["abs_mean_max"] < 1e-2 and abs(stats["inner_training"]["sd_median"] - 1) < 1e-2, stats
    assert stats["test"]["abs_mean_max"] > 0.05, stats
    LOCK.write_text(json.dumps({
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "status": "post hoc; written after all asymmetric-normalization results were seen",
        "question": "does the joint-minus-audio decision hold when train, validation, and test are normalized alike",
        "normalization": "one mean and SD per channel pooled over inner-training frames, applied to all clips; "
                         "no held-out or per-speaker statistics",
        "design": "50 folders, BatchNorm2d; joint and primary audio arms, plus stem-free audio control",
        "seed_offsets": list(F.OFFSETS), "summary": "fold metrics averaged over five seeds; each seed also reported",
        "gain_rule": "Equation (2), unchanged", "report_all_results": True, "bootstrap_seed": BOOT,
        "check_fold1": stats,
    }, indent=2), encoding="utf-8")
    print("TERKUNCI", stats)


def score() -> None:
    data, order = {}, None
    for arm in ARMS:
        for k in range(5):
            path = OUT / f"{arm}_s{k}.json"
            rows = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() else []
            if len(rows) != 50:
                continue
            key = [(r["test_speaker"], r["y_true"]) for r in rows]
            order = order or key
            assert key == order, path
            m = [F.taska.fold_metrics(np.asarray(r["y_true"]), np.asarray(r["y_pred"])) for r in rows]
            data[arm, k] = {"acc": np.array([x["place_accuracy"] for x in m]), "f1": np.array([x["macro_f1"] for x in m])}
    idx = np.random.default_rng(BOOT).integers(0, 50, (N_BOOT, 50))

    def contrast(a: dict, b: dict) -> dict:
        out = {}
        for q in ("acc", "f1"):
            d = a[q] - b[q]
            lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
            out[q] = {"delta": float(d.mean()), "ci": [float(lo), float(hi)]}
        out["equation_2"] = bool(out["acc"]["ci"][0] > 0 and out["f1"]["delta"] >= 0.05)
        return out

    done = {a: [k for k in range(5) if (a, k) in data] for a in ARMS}
    result = {"seeds_complete": done, "arms": {}, "contrasts": {}}
    mean = {a: {q: np.mean([data[a, k][q] for k in done[a]], axis=0) for q in ("acc", "f1")} for a in ARMS if done[a]}
    result["arms"] = {a: {q: float(v[q].mean()) for q in v} for a, v in mean.items()}
    for audio in ("audio_bn", "audio_free"):
        both = [k for k in done["joint_bn"] if k in done[audio]]
        if not both:
            continue
        a, b = ({q: np.mean([data[x, k][q] for k in both], axis=0) for q in ("acc", "f1")} for x in ("joint_bn", audio))
        c = contrast(a, b)
        c["seeds"] = both
        c["per_seed"] = [contrast(data["joint_bn", k], data[audio, k]) for k in both]
        result["contrasts"][audio] = c
        print(f"joint - {audio:10s} seeds={len(both)} acc {c['acc']['delta'] * 100:+.2f} "
              f"[{c['acc']['ci'][0] * 100:+.2f},{c['acc']['ci'][1] * 100:+.2f}] f1 {c['f1']['delta']:+.4f} "
              f"eq2={c['equation_2']} per-seed pass={sum(s['equation_2'] for s in c['per_seed'])}")
    print({a: {q: round(v * 100, 2) for q, v in m.items()} for a, m in result["arms"].items()})
    (OUT / "ringkasan.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        score()
        return
    if torch.__version__ != "2.6.0+cu124" or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    cohort = setup()
    if args.lock:
        lock(cohort)
        return
    assert LOCK.is_file(), "lock the protocol first"
    for k, offset in enumerate(F.OFFSETS):  # joint and audio for all seeds first, then the control
        for arm in ARMS[:2]:
            F.train(OUT / f"{arm}_s{k}.json", "folder50", arm, offset, cohort)
        print(f"SEED {k} SELESAI", flush=True)
        score()
    for k, offset in enumerate(F.OFFSETS):
        F.train(OUT / f"audio_free_s{k}.json", "folder50", "audio_free", offset, cohort)
    print("SELESAI", flush=True)
    score()


if __name__ == "__main__":
    main()
