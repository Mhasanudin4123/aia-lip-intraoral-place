"""Clean 50-fold retraining on Task A, purified place of articulation.

Task A is the phoneme named in the file stem: /b, p, m/ labial, /t, d, n/
alveolar, /f/ labiodental. Task B folder routing, which places /n/ inside
/M/–/N/ in the labial bin, is not a training target and is not a score.

The therapist folder is removed from training, inner validation, and testing.
Each retained speaker keeps seed 42 plus its index in the original 51-speaker
alphabetical roster. The architecture, loss, and optimizer match the Task B
clean retraining. Equation (2) is not changed. Bootstrap seed 20261230 was
locked for the matched-encoder contrast before this run is scored. Seed
20261231 was locked for the mouth-only contrast against an always-labial rule.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

import latih_ablasi_seragam as base
from latih_tempat_murni import EXPECTED, PURIFIED, align, pure_labels
from loso51_mouth_roi_3dcnn_arm import (
    BATCH as MOUTH_BATCH,
    EPOCHS as MOUTH_EPOCHS,
    LR as MOUTH_LR,
    PATIENCE as MOUTH_PATIENCE,
    VIS_ARCHIVE,
    WD as MOUTH_WD,
    PlaceVisualModel,
    class_weights as mouth_weights,
    cmvn_intra,
    run_epoch as mouth_epoch,
)
from loso51_two_stage_place50_arm import CLASS_TO_ID, PLACE_OF_CLASS

OUT = base.ROOT / "hasil" / "taskA_50"
THERAPIST = base.THERAPIST_NAME
ENCODER_SEED = 20261230
MOUTH_SEED = 20261231
REQUIRED_TORCH = "2.6.0+cu124"
ENCODER_ARMS = ("audio", "mouth", "joint")
NAMES = ("labial", "alveolar", "labiodental")


def roster(speakers: np.ndarray) -> list[str]:
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if THERAPIST not in unique or len(unique) != 51:
        raise SystemExit(f"expected 51 speakers including {THERAPIST}, found {len(unique)}")
    if int(np.sum(speakers == THERAPIST)) != 81:
        raise SystemExit("expected 81 therapist clips")
    if int(np.sum(speakers != THERAPIST)) != 814:
        raise SystemExit("expected 814 clips after the therapist folder is removed")
    return unique


def assert_clean(speakers, tr_idx, va_idx, test_idx, kept: list[str]) -> None:
    parts = (tr_idx, va_idx, test_idx)
    for idx in parts:
        if np.any(speakers[idx] == THERAPIST):
            raise SystemExit("therapist clip entered a split")
    seen = [set(speakers[idx].tolist()) for idx in parts]
    if seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]:
        raise SystemExit("speaker overlap across train, validation, and test")
    if set().union(*seen) != set(kept):
        raise SystemExit("a retained speaker is missing from the fold")
    if len(tr_idx) + len(va_idx) + len(test_idx) != 814:
        raise SystemExit("fold does not partition the 814 retained clips")
    if len(seen[0]) != 39 or len(seen[1]) != 10 or len(seen[2]) != 1:
        raise SystemExit(f"unexpected speaker counts train={len(seen[0])} val={len(seen[1])}")


def label_audit(letters: np.ndarray, folders: np.ndarray) -> dict:
    if len(letters) != 895:
        raise SystemExit("label audit expected 895 clips")
    task_a = np.asarray([PURIFIED[ch] for ch in letters], dtype=np.int64)
    task_b = PLACE_OF_CLASS[np.asarray([CLASS_TO_ID[str(c)] for c in folders], dtype=np.int64)]
    counts = {ch: int((letters == ch).sum()) for ch in EXPECTED}
    if counts != EXPECTED:
        raise SystemExit(f"stem counts drifted: {counts}")
    n_in_mn = int(np.sum((letters == "N") & (folders == "M_N")))
    if n_in_mn != 68:
        raise SystemExit(f"expected 68 /n/ clips inside /M/–/N/, found {n_in_mn}")
    disagree = int(np.sum(task_a != task_b))
    if disagree != 76:
        raise SystemExit(f"expected 76 stem-folder bin disagreements, found {disagree}")
    moved = int(np.sum((task_a == 1) & (task_b == 0) & (letters == "N") & (folders == "M_N")))
    if moved != 68:
        raise SystemExit(f"expected those 68 /n/ clips to be alveolar on Task A and labial on Task B, found {moved}")
    return {
        "task": "A_purified_phoneme_place",
        "stem_counts": counts,
        "task_a_counts": {name: int((task_a == i).sum()) for i, name in enumerate(NAMES)},
        "task_b_counts": {name: int((task_b == i).sum()) for i, name in enumerate(NAMES)},
        "n_inside_M_N": n_in_mn,
        "stem_folder_bin_disagreements": disagree,
        "alveolar_n_labeled_labial_by_task_b": moved,
    }


def fold_metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, np.int64)
    y_pred = np.asarray(y_pred, np.int64)
    present = [k for k in (0, 1, 2) if np.any(y_true == k)]
    recalls = []
    for k in present:
        denom = int(np.sum(y_true == k))
        recalls.append(float(np.sum((y_true == k) & (y_pred == k)) / denom))
    return {
        "place_accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=present, zero_division=0)),
        "balanced_accuracy": float(np.mean(recalls)) if recalls else 0.0,
        "alveolar_to_labial": int(np.sum((y_true == 1) & (y_pred == 0))),
        "n_alveolar": int(np.sum(y_true == 1)),
        "n_labial": int(np.sum(y_true == 0)),
        "n_labiodental": int(np.sum(y_true == 2)),
        "alveolar_recall_n": int(np.sum((y_true == 1) & (y_pred == 1))),
        "labial_recall_n": int(np.sum((y_true == 0) & (y_pred == 0))),
        "n_correct": int(np.sum(y_true == y_pred)),
        "n_test": int(len(y_true)),
    }


def read_folds(path: Path, stamp: dict, kind: str) -> list:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("label_set") != "task_a_purified":
        raise SystemExit(f"{path.name} is not a Task A ledger")
    if payload.get("therapist_excluded_from_all_splits") is not True:
        raise SystemExit(f"{path.name} is not a clean therapist-excluded ledger")
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    if payload.get("kind") != kind:
        raise SystemExit(f"{path.name} kind mismatch")
    return payload.get("folds", [])


def write_payload(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_encoder(mode: str, y_place: np.ndarray, speakers: np.ndarray, unique: list[str], stamp: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    acoustic, formants, roi, intra, lengths, loaded_speakers, _labels, _routing, routing_place = base.load_arrays()
    if not np.array_equal(loaded_speakers, speakers):
        raise SystemExit("speaker order drifted while loading the matched encoder")
    if np.array_equal(y_place, routing_place):
        raise SystemExit("Task A labels are identical to Task B routing labels")
    n_params = sum(p.numel() for p in base.Place50Encoder().parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"Place50Encoder drifted: {n_params}")
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    path = OUT / f"encoder_{mode}.json"
    folds = read_folds(path, stamp, "matched_encoder")
    print(f"resume encoder {mode} from {len(folds)} clean Task A folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        if max_folds:
            if np.any(speakers[np.concatenate([tr_idx, va_idx, test_idx])] == THERAPIST):
                raise SystemExit("therapist clip entered a partial fold")
        else:
            assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = base.Place50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: base.ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, mode)
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=base.collate),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=base.collate),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=base.collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            base.run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = base.run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = base.run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{mode} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"encoder {mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "therapist_clips_in_train": 0,
                "therapist_clips_in_inner_validation": 0,
                "therapist_clips_in_test": 0,
                "selected_epoch": int(best_ep),
                "n_params": int(n_params),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": yt.astype(int).tolist(),
                "y_pred": pred.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_payload(
            path,
            {
                "kind": "matched_encoder",
                "mode": mode,
                "label_set": "task_a_purified",
                "therapist_excluded_from_all_splits": True,
                "n_params": int(n_params),
                "outputs": list(NAMES),
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
        )
        del model
        torch.cuda.empty_cache()


class MouthPack(Dataset):
    def __init__(self, roi, intra, lengths, y_place, indices):
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.y = y_place
        self.indices = np.asarray(indices, np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        return (
            torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0),
            torch.from_numpy(self.intra[idx, :t].astype(np.float32)),
            torch.tensor(int(self.y[idx]), dtype=torch.long),
            t,
        )


def collate_mouth(batch):
    rs, ios, ys, lens = zip(*batch)
    t_max = max(lens)
    b = len(batch)
    r = torch.zeros(b, t_max, 64, 64)
    io = torch.zeros(b, t_max, 4)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i in range(b):
        t = lens[i]
        r[i, :t] = rs[i]
        io[i, :t] = ios[i]
        mask[i, :t] = True
    return r, io, torch.stack(ys), mask


def train_mouth3d(y_place: np.ndarray, speakers: np.ndarray, unique: list[str], stamp: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    vis = np.load(VIS_ARCHIVE, allow_pickle=True)
    vis_speakers = vis["speakers"].astype(str)
    if not np.array_equal(vis_speakers, speakers):
        raise SystemExit("mouth archive speaker order does not match the purified label order")
    lengths = vis["lengths"].astype(np.int32)
    roi = vis["mouth_roi"]
    intra = vis["intra_oral"]
    n_params = sum(p.numel() for p in PlaceVisualModel().parameters())
    if n_params != 142_419:
        raise SystemExit(f"mouth-only parameter count drifted: {n_params}")
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    path = OUT / "mouth3d.json"
    folds = read_folds(path, stamp, "mouth3d")
    print(f"resume mouth3d from {len(folds)} clean Task A folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        if max_folds:
            if np.any(speakers[np.concatenate([tr_idx, va_idx, test_idx])] == THERAPIST):
                raise SystemExit("therapist clip entered a partial mouth fold")
        else:
            assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        intra_n = cmvn_intra(intra, lengths, speakers, tr_idx, apply_idx)
        model = PlaceVisualModel().to(device)
        opt = AdamW(model.parameters(), lr=MOUTH_LR, weight_decay=MOUTH_WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = mouth_weights(y_place[tr_idx], 3)
        pack = lambda idx: MouthPack(roi, intra_n, lengths, y_place, idx)
        loaders = {
            "tr": DataLoader(pack(tr_idx), MOUTH_BATCH, True, collate_fn=collate_mouth),
            "va": DataLoader(pack(va_idx), MOUTH_BATCH, False, collate_fn=collate_mouth),
            "te": DataLoader(pack(test_idx), MOUTH_BATCH, False, collate_fn=collate_mouth),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, MOUTH_EPOCHS + 1):
            mouth_epoch(model, loaders["tr"], opt, weights, device, True, place_mode=True, scaler=scaler)
            va_loss, _, _ = mouth_epoch(model, loaders["va"], opt, weights, device, False, place_mode=True)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= MOUTH_PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"mouth fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, yp = mouth_epoch(model, loaders["te"], opt, weights, device, False, place_mode=True)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"mouth fold {fi + 1} prediction order mismatch")
        metrics = fold_metrics(yt, yp)
        elapsed = time.perf_counter() - started
        print(
            f"mouth3d fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "selected_epoch": int(best_ep),
                "n_params": int(n_params),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": yt.astype(int).tolist(),
                "y_pred": yp.astype(int).tolist(),
            }
        )
        write_payload(
            path,
            {
                "kind": "mouth3d",
                "mode": "mouth3d",
                "label_set": "task_a_purified",
                "therapist_excluded_from_all_splits": True,
                "n_params": int(n_params),
                "outputs": list(NAMES),
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
        )
        del model
        torch.cuda.empty_cache()


def stack_folds(path: Path) -> tuple[list, np.ndarray, np.ndarray]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("folds_completed") != 50:
        raise SystemExit(f"{path.name} needs 50 folds")
    if payload.get("label_set") != "task_a_purified":
        raise SystemExit(f"{path.name} is not Task A")
    rows, true_all, pred_all = [], [], []
    for fold in payload["folds"]:
        y_true = np.asarray(fold["y_true"], np.int64)
        y_pred = np.asarray(fold["y_pred"], np.int64)
        metrics = fold_metrics(y_true, y_pred)
        if abs(metrics["place_accuracy"] - float(fold["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{path.name} fold {fold['fold']} accuracy does not match stored labels")
        row = dict(fold)
        row.update(metrics)
        rows.append(row)
        true_all.append(y_true)
        pred_all.append(y_pred)
    return rows, np.concatenate(true_all), np.concatenate(pred_all)


def arm_block(name: str, rows: list, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    acc = np.asarray([r["place_accuracy"] for r in rows], np.float64)
    f1 = np.asarray([r["macro_f1"] for r in rows], np.float64)
    bal = np.asarray([r["balanced_accuracy"] for r in rows], np.float64)
    err = np.asarray([r["alveolar_to_labial"] for r in rows], np.float64)
    return {
        "arm": name,
        "n_folds": len(rows),
        "n_clips": int(len(y_true)),
        "speaker_equal_accuracy": float(acc.mean()),
        "speaker_equal_accuracy_sd": float(acc.std(ddof=1)),
        "speaker_equal_macro_f1": float(f1.mean()),
        "speaker_equal_macro_f1_sd": float(f1.std(ddof=1)),
        "speaker_equal_balanced_accuracy": float(bal.mean()),
        "speaker_equal_balanced_accuracy_sd": float(bal.std(ddof=1)),
        "pooled_accuracy": float(np.mean(y_true == y_pred)),
        "pooled_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "n_correct": int(np.sum(y_true == y_pred)),
        "alveolar_to_labial": int(np.sum((y_true == 1) & (y_pred == 0))),
        "alveolar_n": int(np.sum(y_true == 1)),
        "alveolar_recall_n": int(np.sum((y_true == 1) & (y_pred == 1))),
        "labial_n": int(np.sum(y_true == 0)),
        "labial_recall_n": int(np.sum((y_true == 0) & (y_pred == 0))),
        "labiodental_n": int(np.sum(y_true == 2)),
        "labiodental_recall_n": int(np.sum((y_true == 2) & (y_pred == 2))),
        "fold_accuracy": acc.tolist(),
        "fold_macro_f1": f1.tolist(),
        "fold_balanced_accuracy": bal.tolist(),
        "fold_alveolar_to_labial": err.astype(int).tolist(),
        "test_speaker": [r["test_speaker"] for r in rows],
    }


def always_block(rows_source: list) -> dict:
    rows = []
    true_all, pred_all = [], []
    for fold in rows_source:
        y_true = np.asarray(fold["y_true"], np.int64)
        y_pred = np.zeros_like(y_true)
        metrics = fold_metrics(y_true, y_pred)
        row = {"test_speaker": fold["test_speaker"], "y_true": y_true.tolist(), "y_pred": y_pred.tolist()}
        row.update(metrics)
        rows.append(row)
        true_all.append(y_true)
        pred_all.append(y_pred)
    return arm_block("always_labial", rows, np.concatenate(true_all), np.concatenate(pred_all))


def contrast(arms: dict, left: str, right: str, seed: int) -> dict:
    return {
        "speaker_equal_accuracy": base.paired(arms[left]["fold_accuracy"], arms[right]["fold_accuracy"], seed),
        "macro_f1": base.paired(arms[left]["fold_macro_f1"], arms[right]["fold_macro_f1"], seed),
        "balanced_accuracy": base.paired(
            arms[left]["fold_balanced_accuracy"], arms[right]["fold_balanced_accuracy"], seed
        ),
        "alveolar_to_labial": base.paired(
            arms[left]["fold_alveolar_to_labial"], arms[right]["fold_alveolar_to_labial"], seed
        ),
    }


def public(arm: dict) -> dict:
    return {k: v for k, v in arm.items() if not k.startswith("fold_") and k != "test_speaker"}


def paper_numbers(summary: dict) -> dict:
    def pct(x):
        return round(float(x) * 100, 2)

    def num(x, nd):
        return round(float(x), nd)

    arms = {}
    for name, arm in summary["arms"].items():
        arms[name] = {
            "fold_mean_pct": pct(arm["speaker_equal_accuracy"]),
            "sd_pct": pct(arm["speaker_equal_accuracy_sd"]),
            "pooled_pct": pct(arm["pooled_accuracy"]),
            "fold_macro_f1": num(arm["speaker_equal_macro_f1"], 3),
            "fold_balanced_accuracy": num(arm["speaker_equal_balanced_accuracy"], 3),
            "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
            "labial_recall": f"{arm['labial_recall_n']}/{arm['labial_n']}",
            "alveolar_recall": f"{arm['alveolar_recall_n']}/{arm['alveolar_n']}",
            "labiodental_recall": f"{arm['labiodental_recall_n']}/{arm['labiodental_n']}",
            "n_correct": arm["n_correct"],
            "n_clips": arm["n_clips"],
        }
    contrasts = {}
    for name, block in summary["contrasts"].items():
        contrasts[name] = {}
        for metric, row in block.items():
            if metric == "speaker_equal_accuracy":
                contrasts[name][metric] = {
                    "points": pct(row["mean_delta"]),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci_points": [pct(v) for v in row["cluster_ci_95"]],
                }
            elif metric == "alveolar_to_labial":
                contrasts[name][metric] = {
                    "mean_delta": num(row["mean_delta"], 2),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci": [num(v, 2) for v in row["cluster_ci_95"]],
                }
            else:
                contrasts[name][metric] = {
                    "mean_delta": num(row["mean_delta"], 3),
                    "d": num(row["cohens_d"], 2),
                    "p": num(row["wilcoxon_p"], 3),
                    "ci": [num(v, 3) for v in row["cluster_ci_95"]],
                }
    return {
        "arms": arms,
        "contrasts": contrasts,
        "equation_2_passed": summary.get("equation_2_passed"),
    }


def compare(audit: dict) -> None:
    arms = {}
    speakers = None
    for mode in ENCODER_ARMS:
        rows, y_true, y_pred = stack_folds(OUT / f"encoder_{mode}.json")
        arms[mode] = arm_block(mode, rows, y_true, y_pred)
        order = arms[mode]["test_speaker"]
        if speakers is None:
            speakers = order
        elif order != speakers:
            raise SystemExit(f"{mode} speaker order drifted")
        if THERAPIST in order:
            raise SystemExit(f"{mode} still tests the therapist folder")
    crop = contrast(arms, "joint", "audio", ENCODER_SEED)
    mouth_gap = contrast(arms, "mouth", "audio", ENCODER_SEED)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": "clean_50_fold_task_a_purified_place",
        "label_set": "task_a_purified",
        "label_audit": audit,
        "therapist_excluded_from": ["training", "inner_validation", "testing"],
        "equation_2_passed": passed,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": base.F1_GAIN_MIN,
            "boot_seed": ENCODER_SEED,
            "n_boot": base.N_BOOT,
            "applied_to_folds": 50,
            "rule_changed_after_seeing_results": False,
        },
        "arms": {name: public(arms[name]) for name in ENCODER_ARMS},
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
    }
    mouth_path = OUT / "mouth3d.json"
    if mouth_path.is_file() and json.loads(mouth_path.read_text(encoding="utf-8")).get("folds_completed") == 50:
        rows, y_true, y_pred = stack_folds(mouth_path)
        if [r["test_speaker"] for r in rows] != speakers:
            raise SystemExit("mouth3d speaker order drifted")
        arms["mouth3d"] = arm_block("mouth3d", rows, y_true, y_pred)
        arms["always_labial"] = always_block(rows)
        summary["arms"]["mouth3d"] = public(arms["mouth3d"])
        summary["arms"]["always_labial"] = public(arms["always_labial"])
        summary["contrasts"]["mouth3d_minus_always"] = contrast(arms, "mouth3d", "always_labial", MOUTH_SEED)
        summary["mouth_seed"] = MOUTH_SEED
    summary["paper_rounding"] = paper_numbers(summary)
    write_payload(OUT / "ringkasan.json", summary)
    print(json.dumps({"equation_2_passed": passed, "paper_rounding": summary["paper_rounding"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "encoder", "mouth3d", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        pass
    elif torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = base.environment()
    _sha, letters, y_bidi = pure_labels(Path(base.ARCHIVE))
    archive = np.load(base.ARCHIVE, allow_pickle=True)
    speakers = archive["speakers"].astype(str)
    folders = archive["labels"].astype(str)
    if not np.array_equal(archive["sha256"].astype(str), _sha):
        raise SystemExit("bidi hash order drifted")
    unique = roster(speakers)
    audit = label_audit(letters, folders)
    kept = speakers != THERAPIST
    audit["retained_task_a_counts"] = {name: int((y_bidi[kept] == i).sum()) for i, name in enumerate(NAMES)}
    audit["retained_clips"] = 814
    audit["retained_speakers"] = 50
    write_payload(OUT / "audit_label.json", audit)
    print(json.dumps(audit, indent=2), flush=True)
    if args.audit_only:
        return
    vis_sha, _vis_letters, y_vis = pure_labels(Path(VIS_ARCHIVE))
    vis = np.load(VIS_ARCHIVE, allow_pickle=True)
    if not np.array_equal(vis["sha256"].astype(str), vis_sha):
        raise SystemExit("mouth archive hash order drifted")
    if not np.array_equal(align(archive["sha256"].astype(str), vis_sha, y_vis), y_bidi):
        raise SystemExit("purified labels disagree across the two feature archives")
    vis_speakers = vis["speakers"].astype(str)
    if args.compare_only:
        compare(audit)
        return
    if args.arm in ("audio", "mouth", "joint"):
        train_encoder(args.arm, y_bidi, speakers, unique, stamp, args.max_folds)
    elif args.arm == "encoder":
        for mode in ENCODER_ARMS:
            train_encoder(mode, y_bidi, speakers, unique, stamp, args.max_folds)
    elif args.arm == "mouth3d":
        train_mouth3d(y_vis, vis_speakers, unique, stamp, args.max_folds)
    else:
        for mode in ENCODER_ARMS:
            train_encoder(mode, y_bidi, speakers, unique, stamp, args.max_folds)
        if not args.max_folds:
            compare(audit)
        train_mouth3d(y_vis, vis_speakers, unique, stamp, args.max_folds)
    if not args.max_folds and args.arm in ("all", "encoder", "mouth3d"):
        compare(audit)


if __name__ == "__main__":
    main()
