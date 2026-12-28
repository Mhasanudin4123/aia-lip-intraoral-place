"""Factorial: split (50 folders / 42 child groups) x stem normalization (BatchNorm / GroupNorm)
x audio control (zero crop through the stem / stem-free), five seeds. Post hoc.

  python latih_faktorial.py --check   # retrain 2 folds of existing cells and compare predictions
  python latih_faktorial.py           # train the missing cells (resumable), then score
  python latih_faktorial.py --score

Ledgers hold folder names: do not publish them as they are.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HASIL = ROOT / "hasil"
OUT = HASIL / "faktorial_20261227"
sys.path[:0] = [str(HERE), str(HASIL / "reset_pelacak"), str(HASIL), r"<PROJECT_ROOT>/P1_Inass\Scripts"]

import numpy as np
import torch
from scipy.stats import wilcoxon
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih50 as L
import latih_anak42 as anak42

base, taska, joint, groupnorm = L.base, L.taska, L.joint_keep, L.groupnorm
OFFSETS = (0, 1000, 2000, 3000, 4000)
SPLITS, NORMS = ("folder50", "anak42"), ("bn", "gn")
ARMS = ("joint_bn", "joint_gn", "audio_bn", "audio_gn", "audio_free")
BOOT, N_BOOT = 20261360, 10000


def existing(split: str, arm: str, k: int) -> Path | None:
    """Ledger of an identical earlier run, if there is one."""
    lima = HASIL / "lanjutan_20261226" / "lima_seed" / f"s{k}"
    if split == "folder50" and arm == "audio_bn":
        return HASIL / "cmvn_dalam" / "taskA_50" / "encoder_audio.json" if k == 0 else lima / "audio" / "encoder_audio.json"
    if split == "folder50" and arm == "joint_bn":
        return (L.OUT / "mask_utama_audio_tetap" / "taskA_joint.json") if k == 0 else lima / "joint" / "taskA_joint.json"
    if split == "anak42" and arm in ("joint_gn", "audio_free"):
        name = "joint" if arm == "joint_gn" else "audio"
        return HASIL / "utama_anak42" / (f"{name}.json" if k == 0 else f"{name}_s{k}.json")
    return None


def groups(split: str, cohort: dict) -> np.ndarray:
    speakers = cohort["speakers"]
    if split == "folder50":
        return speakers
    mapping, n = anak42.merge_map("participant_group")
    if n != 42:
        raise SystemExit(f"expected 42 child groups, got {n}")
    return np.asarray([mapping.get(str(s), str(s)) for s in speakers])


def train(path: Path, split: str, arm: str, offset: int, cohort: dict, limit: int = 0) -> list:
    device = torch.device("cuda")
    speakers, y, lengths = groups(split, cohort), cohort["y_pure"], cohort["lengths"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    kept = [s for s in unique if s != base.THERAPIST_NAME]
    if len(kept) != (50 if split == "folder50" else 42):
        raise SystemExit("wrong number of folds")
    folds = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() and not limit else []
    kind = arm.split("_")[0]
    for fi, spk in enumerate(kept[:limit] if limit else kept):
        if fi < len(folds):
            continue
        start = time.perf_counter()
        seed = base.SEED0 + unique.index(spk)
        base.seed_all(seed + offset)  # offset changes initialization and batch order only
        te = np.flatnonzero(speakers == spk)
        pool = np.flatnonzero((speakers != spk) & (speakers != base.THERAPIST_NAME))
        tr, va = base.split_inner(pool, speakers, 0.2, seed)
        if set(speakers[tr]) & set(speakers[va]) or spk in set(speakers[tr]) | set(speakers[va]):
            raise SystemExit("group overlap between train, validation, and test")
        ac, fo, io = base.normalize(kind, cohort["acoustic"], cohort["formants"], cohort["intra"], lengths,
                                    speakers, tr, te, np.concatenate([tr, va, te]))
        if arm in ("audio_bn", "audio_gn"):  # primary audio arm: zero crop passes the stem
            model = base.Place50Encoder()
            pack = lambda idx: base.ModePack(ac, fo, cohort["roi"], io, lengths, y, idx, "audio")
            collate, epoch_fn = base.collate, base.run_epoch
        else:  # joint arm, or audio with every frame withheld from the stem
            model = joint.AudioRetainedJointEncoder()
            empty = np.ones_like(cohort["empty"]) if arm == "audio_free" else cohort["empty"]
            pack = lambda idx: joint.JointPack(ac, fo, cohort["roi"], io, lengths, empty, y, idx)
            collate, epoch_fn = joint.collate_joint, joint.run_epoch
        if arm.endswith("_gn"):
            model = groupnorm.use_groupnorm(model)
        model = model.to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda")
        w = base.class_weights(y[tr], 3)
        load = lambda idx, shuffle: DataLoader(pack(idx), base.BATCH, shuffle, collate_fn=collate)
        trl, val, tel = load(tr, True), load(va, False), load(te, False)
        best, state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            epoch_fn(model, trl, opt, w, device, True, scaler)
            loss = epoch_fn(model, val, opt, w, device, False)[0]
            if loss < best - 1e-6:
                best, best_ep, stale = loss, ep, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        model.load_state_dict(state)
        _, yt, logits = epoch_fn(model, tel, opt, w, device, False)
        if not np.array_equal(yt, y[te]):
            raise SystemExit("prediction order mismatch")
        pred = base.softmax(logits).argmax(1)
        print(f"{split}/{arm} s{offset // 1000} fold {fi + 1}/{len(kept)} ep={best_ep} "
              f"acc={np.mean(pred == yt):.4f} {time.perf_counter() - start:.1f}s", flush=True)
        folds.append({"fold": fi + 1, "seed": int(seed + offset), "test_speaker": spk,
                      "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                      "y_pred": pred.astype(int).tolist()})
        if not limit:
            path.write_text(json.dumps({"folds": folds}), encoding="utf-8")
        del model
        torch.cuda.empty_cache()
    return folds


def predictions(row: dict) -> list:
    return row["y_pred"] if "y_pred" in row else np.asarray(row["proba"]).argmax(1).tolist()


def check(cohort: dict) -> None:
    result = {}
    for split, arm, k in (("folder50", "audio_bn", 0), ("folder50", "joint_bn", 0), ("folder50", "joint_bn", 1),
                          ("anak42", "joint_gn", 0), ("anak42", "audio_free", 1)):
        old = json.loads(existing(split, arm, k).read_text(encoding="utf-8"))["folds"]
        new = train(OUT / "cek.json", split, arm, OFFSETS[k], cohort, limit=3)
        result[f"{split}/{arm}/s{k}"] = all(
            a["test_speaker"] == b["test_speaker"] and a["y_true"] == b["y_true"]
            and predictions(a) == b["y_pred"] and a["selected_epoch"] == b["selected_epoch"]
            for a, b in zip(old, new))
    (OUT / "cek_reproduksi.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("REPRODUKSI", result)


def ledger(split: str, arm: str, k: int) -> Path:
    return existing(split, arm, k) or OUT / split / f"{arm}_s{k}.json"


def score() -> None:
    result = {}
    for split in SPLITS:
        n = 50 if split == "folder50" else 42
        data, order = {}, None
        for arm in ARMS:
            for k in range(5):
                rows = json.loads(ledger(split, arm, k).read_text(encoding="utf-8"))["folds"]
                key = [(r["test_speaker"], r["y_true"]) for r in rows]
                order = order or key
                if len(rows) != n or key != order:
                    raise SystemExit(f"{split} {arm} s{k}: folds missing or not aligned")
                m = [taska.fold_metrics(np.asarray(r["y_true"]), np.asarray(predictions(r))) for r in rows]
                data[arm, k] = {"acc": np.array([x["place_accuracy"] for x in m]),
                                "f1": np.array([x["macro_f1"] for x in m])}
        mean = {a: {q: np.mean([data[a, k][q] for k in range(5)], axis=0) for q in ("acc", "f1")} for a in ARMS}
        idx = np.random.default_rng(BOOT).integers(0, n, (N_BOOT, n))

        def contrast(a: dict, b: dict) -> dict:
            out = {}
            for q in ("acc", "f1"):
                d = a[q] - b[q]
                lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
                out[q] = {"delta": float(d.mean()), "ci": [float(lo), float(hi)], "p": float(wilcoxon(d).pvalue)}
            out["equation_2"] = bool(out["acc"]["ci"][0] > 0 and out["f1"]["delta"] >= 0.05)
            return out

        res = {"arms": {a: {q: float(v[q].mean()) for q in v} for a, v in mean.items()}, "contrasts": {}}
        for norm in NORMS:
            for control, audio in (("stem", f"audio_{norm}"), ("free", "audio_free")):
                c = contrast(mean[f"joint_{norm}"], mean[audio])
                c["per_seed"] = [contrast(data[f"joint_{norm}", k], data[audio, k]) for k in range(5)]
                res["contrasts"][f"{norm}_{control}"] = c
                print(f"{split:8s} {norm} {control:4s} acc {c['acc']['delta'] * 100:+.2f} "
                      f"[{c['acc']['ci'][0] * 100:+.2f},{c['acc']['ci'][1] * 100:+.2f}] "
                      f"f1 {c['f1']['delta']:+.4f} eq2={c['equation_2']} "
                      f"seeds={sum(s['equation_2'] for s in c['per_seed'])}/5")
        result[split] = res
    (OUT / "ringkasan.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        score()
        return
    if torch.__version__ != "2.6.0+cu124" or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / "protokol_terkunci.json"
    if not lock.is_file():
        lock.write_text(json.dumps({
            "locked_on": datetime.now().isoformat(timespec="seconds"),
            "status": "post hoc; written after all earlier folder-split and child-grouped results were seen",
            "question": "which of split, stem normalization, or audio control changes the decision",
            "design": "2 x 2 x 2: split (50 folders, 42 child groups) x stem (BatchNorm, GroupNorm) x "
                      "audio control (zero crop through the stem, stem-free); joint minus audio",
            "seed_offsets": list(OFFSETS), "summary": "fold metrics averaged over five seeds",
            "gain_rule": "Equation (2), unchanged", "report_all_cells": True, "bootstrap_seed": BOOT,
            "reuse": "existing ledgers only if retrained check folds give identical predictions and epochs",
        }, indent=2), encoding="utf-8")
    L.inner.patch_cmvn()
    cohort = L.install_cohort()
    if args.check:
        check(cohort)
        return
    repro = json.loads((OUT / "cek_reproduksi.json").read_text(encoding="utf-8"))
    if not all(ok for name, ok in repro.items() if name != "folder50/audio_bn/s0"):
        raise SystemExit("reproduction check failed: do not mix old and new ledgers")
    for k, offset in enumerate(OFFSETS):
        for split in SPLITS:
            (OUT / split).mkdir(exist_ok=True)
            for arm in ARMS:
                if existing(split, arm, k) is None:
                    train(OUT / split / f"{arm}_s{k}.json", split, arm, offset, cohort)
    print("SELESAI", flush=True)
    score()


if __name__ == "__main__":
    main()
