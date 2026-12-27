"""Retrain the three matched place arms in one software environment.

The locked ablation kept the joint arm from an earlier audiovisual run
(loso51_two_stage_place50.json, both_retrained false). This script trains
acoustic frames (0, 0, A), the mouth crop (V, C, 0), and joint audiovisual
(V, C, A) from scratch, in that order, with the same Place50Encoder, the
same seed schedule 42 + fold, and the same inner-speaker split. Outputs
stay in this project. The earlier ledgers are not overwritten.

Streams that remain visible are cepstrally normalized from inner-training
speakers, then again on the held-out speaker, as in the arm that originally
used those streams. Replaced streams are exact zeros and are not normalized.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

SCRIPTS = Path(r"<PROJECT_ROOT>/P1_Inass\Scripts")
sys.path.insert(0, str(SCRIPTS))
from loso51_two_stage_place50_arm import (  # noqa: E402
    ARCHIVE,
    BATCH,
    CLASS_TO_ID,
    EPOCHS,
    LR,
    PATIENCE,
    PLACE_NAMES,
    PLACE_OF_CLASS,
    REFERENCE,
    SEED0,
    WD,
    Place50Encoder,
    class_weights,
    cmvn_seq,
    collate,
    run_epoch,
    seed_all,
    softmax,
    split_inner,
)

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
OUT = ROOT / "hasil" / "ablasi_seragam"
CROP_ARCHIVE = Path(r"<PROJECT_ROOT>/P1_Inass\p0_output\features_mouth_roi_intraoral_50hz_loso51.npz")
MODES = ("audio", "mouth", "joint")
F1_GAIN_MIN = 0.05
N_BOOT = 10_000
BOOT_SEED = 20261123
THERAPIST_SEED = 20261215
THERAPIST_NAME = "Terapis"
LOCKED_PARAMS = 76719


class ModePack:
    """One clip view. A replaced stream is a zero tensor of the true length."""

    def __init__(self, ac, fo, roi, intra, lengths, y_place, indices, mode):
        self.ac = ac
        self.fo = fo
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.y = y_place
        self.indices = np.asarray(indices, np.int64)
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        if self.mode == "mouth":
            acoustic = torch.zeros(t, 384)
            formants = torch.zeros(t, 7)
        else:
            acoustic = torch.from_numpy(self.ac[idx, :t].astype(np.float32))
            formants = torch.from_numpy(self.fo[idx, :t].astype(np.float32))
        if self.mode == "audio":
            roi = torch.zeros(t, 64, 64)
            intra = torch.zeros(t, 4)
        else:
            roi = torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0)
            intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return acoustic, formants, roi, intra, y, t


def environment() -> dict:
    archive = Path(ARCHIVE)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    return {
        "python": sys.version,
        "python_implementation": platform.python_implementation(),
        "executable": sys.executable,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "feature_archive": str(archive),
        "feature_archive_sha256": digest,
        "feature_archive_bytes": archive.stat().st_size,
        "whisper_checkpoint_name": "openai/whisper-tiny",
        "whisper_revision_in_archive": False,
        "shared_feature_archive": True,
        "seed0": SEED0,
        "batch": BATCH,
        "lr": LR,
        "weight_decay": WD,
        "epochs": EPOCHS,
        "patience": PATIENCE,
        "amp": bool(torch.cuda.is_available()),
    }


def load_arrays():
    z = np.load(ARCHIVE, allow_pickle=True)
    acoustic = z["acoustic"]
    formants = z["formants"].astype(np.float32)
    roi = z["mouth_roi"]
    intra = z["intra_oral"].astype(np.float32)
    lengths = z["lengths"].astype(np.int32)
    speakers = z["speakers"].astype(str)
    labels = z["labels"].astype(str)
    y = np.asarray([CLASS_TO_ID[str(c)] for c in labels], dtype=np.int64)
    y_place = PLACE_OF_CLASS[y]
    return acoustic, formants, roi, intra, lengths, speakers, labels, y, y_place


def normalize(mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx):
    if mode == "mouth":
        ac_n = acoustic
        fo_n = formants
    else:
        ac_n = cmvn_seq(acoustic.astype(np.float32), lengths, speakers, tr_idx, apply_idx)
        ac_n = cmvn_seq(ac_n, lengths, speakers, test_idx, test_idx)
        fo_n = cmvn_seq(formants, lengths, speakers, tr_idx, apply_idx)
        fo_n = cmvn_seq(fo_n, lengths, speakers, test_idx, test_idx)
    if mode == "audio":
        io_n = intra
    else:
        io_n = cmvn_seq(intra, lengths, speakers, tr_idx, apply_idx)
        io_n = cmvn_seq(io_n, lengths, speakers, test_idx, test_idx)
    return ac_n, fo_n, io_n


def fold_metrics(y5, proba):
    y5 = np.asarray(y5, np.int64)
    proba = np.asarray(proba, np.float64)
    place_true = PLACE_OF_CLASS[y5]
    place_pred = proba.argmax(1)
    alveolar = place_true == 1
    labial = place_true == 0
    return {
        "place_accuracy": float(np.mean(place_true == place_pred)),
        "macro_f1": float(
            f1_score(
                place_true,
                place_pred,
                average="macro",
                labels=[k for k in (0, 1, 2) if np.any(place_true == k)],
                zero_division=0,
            )
        ),
        "alveolar_to_labial": int(np.sum(alveolar & (place_pred == 0))),
        "n_alveolar": int(alveolar.sum()),
        "n_labial": int(labial.sum()),
        "alveolar_recall_n": int(np.sum(alveolar & (place_pred == 1))),
        "labial_recall_n": int(np.sum(labial & (place_pred == 0))),
        "n_correct": int(np.sum(place_true == place_pred)),
        "n_test": int(len(y5)),
        "place_true": place_true,
        "place_pred": place_pred,
    }


def ledger_path(mode: str) -> Path:
    return OUT / f"{mode}.json"


def read_folds(mode: str, stamp: dict) -> list:
    path = ledger_path(mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch and will not be resumed")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("mode") != mode:
        raise SystemExit(f"{path.name} mode mismatch")
    return payload.get("folds", [])


def write_folds(mode: str, stamp: dict, folds: list, n_params: int) -> None:
    zeroed = {
        "audio": "mouth crop and four intra-oral ratios",
        "mouth": "Whisper-last frames and seven formants",
        "joint": "none",
    }[mode]
    ledger_path(mode).write_text(
        json.dumps(
            {
                "mode": mode,
                "input": {"audio": "(0, 0, A)", "mouth": "(V, C, 0)", "joint": "(V, C, A)"}[mode],
                "trained_from_scratch": True,
                "architecture": "Place50Encoder",
                "n_params": int(n_params),
                "zeroed_input": zeroed,
                "outputs": list(PLACE_NAMES),
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_mode(mode: str, max_folds: int, stamp: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acoustic, formants, roi, intra, lengths, speakers, labels, y, y_place = load_arrays()
    n_params = sum(p.numel() for p in Place50Encoder().parameters())
    if n_params != LOCKED_PARAMS:
        raise SystemExit(f"Place50Encoder drifted: {n_params} parameters, locked count is {LOCKED_PARAMS}")

    ref = json.loads(Path(REFERENCE).read_text(encoding="utf-8"))["models"]["STTE-k3"]["folds"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if max_folds:
        unique = unique[:max_folds]
    if unique != [f["test_speaker"] for f in ref[: len(unique)]]:
        raise SystemExit("speaker order mismatch")

    folds = read_folds(mode, stamp)
    if len(folds) > len(unique):
        raise SystemExit(f"{mode} ledger has more folds than this run")
    print(f"resume {mode} from {len(folds)} folds on {device}", flush=True)

    for fi, test_spk in enumerate(unique):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = SEED0 + fi
        seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = split_inner(pool, speakers, 0.2, seed)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = Place50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        w = class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, mode)
        loaders = {
            "tr": DataLoader(pack(tr_idx), BATCH, True, collate_fn=collate),
            "va": DataLoader(pack(va_idx), BATCH, False, collate_fn=collate),
            "te": DataLoader(pack(test_idx), BATCH, False, collate_fn=collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, w, device, True, scaler)
            va_loss, _, _ = run_epoch(model, loaders["va"], opt, w, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, w, device, False)
        proba = softmax(logits)
        if not np.array_equal(y[test_idx], np.asarray(ref[fi]["y_true"], np.int64)):
            raise SystemExit(f"fold {fi + 1} label mismatch vs nested ledger")
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        metrics = fold_metrics(y[test_idx], proba)
        elapsed = time.perf_counter() - started
        print(
            f"{mode} fold {fi + 1}/{len(unique)} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} "
            f"{elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": seed,
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "selected_epoch": best_ep,
                "n_params": int(n_params),
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": y[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_folds(mode, stamp, folds, n_params)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def paired(a, b, boot_seed: int) -> dict:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        raise SystemExit(f"fold mismatch {a.shape} vs {b.shape}")
    delta = a - b
    sd = float(delta.std(ddof=1))
    rng = np.random.default_rng(boot_seed)
    draws = rng.integers(0, len(delta), size=(N_BOOT, len(delta)))
    means = delta[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    if np.allclose(delta, 0):
        p = 1.0
    else:
        p = float(wilcoxon(a, b, zero_method="wilcox", alternative="two-sided").pvalue)
    return {
        "mean_delta": float(delta.mean()),
        "sd_delta": sd,
        "cohens_d": float(delta.mean() / (sd + 1e-12)),
        "wilcoxon_p": p,
        "cluster_ci_95": [float(lo), float(hi)],
        "ci_entirely_above_zero": bool(lo > 0),
        "n_folds": int(len(delta)),
        "n_boot": N_BOOT,
        "boot_seed": boot_seed,
    }


def arm_summary(name, rows, y_true, y_pred):
    acc = np.asarray([r["place_accuracy"] for r in rows], np.float64)
    f1 = np.asarray([r["macro_f1"] for r in rows], np.float64)
    err = np.asarray([r["alveolar_to_labial"] for r in rows], np.float64)
    alveolar = y_true == 1
    labial = y_true == 0
    return {
        "arm": name,
        "n_folds": len(rows),
        "n_clips": int(len(y_true)),
        "speaker_equal_accuracy": float(acc.mean()),
        "speaker_equal_accuracy_sd": float(acc.std(ddof=1)),
        "speaker_equal_macro_f1": float(f1.mean()),
        "speaker_equal_macro_f1_sd": float(f1.std(ddof=1)),
        "pooled_accuracy": float(np.mean(y_true == y_pred)),
        "pooled_macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "n_correct": int(np.sum(y_true == y_pred)),
        "alveolar_to_labial": int(np.sum(alveolar & (y_pred == 0))),
        "alveolar_n": int(alveolar.sum()),
        "alveolar_recall_n": int(np.sum(alveolar & (y_pred == 1))),
        "labial_n": int(labial.sum()),
        "labial_recall_n": int(np.sum(labial & (y_pred == 0))),
        "fold_accuracy": acc.tolist(),
        "fold_macro_f1": f1.tolist(),
        "fold_alveolar_to_labial": err.astype(int).tolist(),
        "test_speaker": [r["test_speaker"] for r in rows],
    }


def predictions(payload):
    true_all, pred_all = [], []
    for fold in payload["folds"]:
        metrics = fold_metrics(fold["y_true"], fold["proba"])
        true_all.append(metrics["place_true"])
        pred_all.append(metrics["place_pred"])
    return np.concatenate(true_all), np.concatenate(pred_all)


def contrast_block(arms, left, right, boot_seed):
    return {
        "speaker_equal_accuracy": paired(arms[left]["fold_accuracy"], arms[right]["fold_accuracy"], boot_seed),
        "macro_f1": paired(arms[left]["fold_macro_f1"], arms[right]["fold_macro_f1"], boot_seed),
        "alveolar_to_labial": paired(
            arms[left]["fold_alveolar_to_labial"], arms[right]["fold_alveolar_to_labial"], boot_seed
        ),
    }


def public_arm(arm):
    return {k: v for k, v in arm.items() if not k.startswith("fold_") and k != "test_speaker"}


def predictions_kept(payload, drop_i):
    true_all, pred_all, rows = [], [], []
    for i, fold in enumerate(payload["folds"]):
        if i == drop_i:
            continue
        metrics = fold_metrics(fold["y_true"], fold["proba"])
        true_all.append(metrics["place_true"])
        pred_all.append(metrics["place_pred"])
        rows.append(fold)
    return rows, np.concatenate(true_all), np.concatenate(pred_all)


def therapist_index(payload):
    dropped = [i for i, fold in enumerate(payload["folds"]) if fold["test_speaker"] == THERAPIST_NAME]
    if len(dropped) != 1:
        raise SystemExit(f"expected one {THERAPIST_NAME} fold, found {len(dropped)}")
    return dropped[0]


def empty_clip_mask(speakers, labels, order):
    z = np.load(CROP_ARCHIVE, allow_pickle=True)
    roi = z["mouth_roi"]
    lengths = z["lengths"].astype(np.int32)
    crop_speakers = z["speakers"].astype(str)
    crop_labels = z["labels"].astype(str)
    if len(crop_speakers) != len(speakers):
        raise SystemExit("crop archive clip count does not match the training archive")
    empty = np.zeros((len(lengths), int(lengths.max())), dtype=bool)
    flat = roi.reshape(len(lengths), roi.shape[1], -1)
    empty[:, : flat.shape[1]] = flat.max(axis=2) == 0
    for i, t in enumerate(lengths):
        empty[i, t:] = False
    any_empty = empty.any(axis=1)
    return crop_speakers, crop_labels, any_empty


def rescore_dropped(payload, speakers, labels, drop):
    accs = []
    correct = 0
    n_keep = 0
    place = np.asarray([0, 0, 1, 2, 1], np.int64)
    for fold in payload["folds"]:
        idx = np.flatnonzero(speakers == fold["test_speaker"])
        if len(idx) != len(fold["y_true"]):
            raise SystemExit(f"fold {fold['fold']} length mismatch against the crop archive")
        expected = np.asarray([CLASS_TO_ID[str(label)] for label in labels[idx]], np.int64)
        if not np.array_equal(expected, np.asarray(fold["y_true"], np.int64)):
            raise SystemExit(f"fold {fold['fold']} is not in crop-archive order")
        keep = ~drop[idx]
        if not np.any(keep):
            raise SystemExit(f"fold {fold['fold']} lost every clip")
        y5 = np.asarray(fold["y_true"], np.int64)[keep]
        pred = np.asarray(fold["proba"], np.float64).argmax(1)[keep]
        hit = place[y5] == pred
        accs.append(float(hit.mean()))
        correct += int(hit.sum())
        n_keep += int(keep.sum())
    accs = np.asarray(accs, np.float64)
    return {
        "n_clips": n_keep,
        "speaker_equal_accuracy": float(accs.mean()),
        "speaker_equal_accuracy_sd": float(accs.std(ddof=1)),
        "pooled_accuracy": float(correct / n_keep),
    }


def compare(stamp: dict) -> None:
    payloads = {}
    arms = {}
    for mode in MODES:
        payload = json.loads(ledger_path(mode).read_text(encoding="utf-8"))
        if payload["folds_completed"] != 51:
            raise SystemExit(f"{mode} needs 51 folds before the comparison")
        payloads[mode] = payload
        y_true, y_pred = predictions(payload)
        arms[mode] = arm_summary(mode, payload["folds"], y_true, y_pred)
    speakers = arms["audio"]["test_speaker"]
    for mode in MODES:
        if arms[mode]["test_speaker"] != speakers:
            raise SystemExit(f"{mode} speaker order drifted")
    if not np.array_equal(predictions(payloads["audio"])[0], predictions(payloads["joint"])[0]):
        raise SystemExit("place labels are not aligned across arms")

    contrasts = {
        "joint_minus_audio": contrast_block(arms, "joint", "audio", BOOT_SEED),
        "mouth_minus_audio": contrast_block(arms, "mouth", "audio", BOOT_SEED),
        "joint_minus_mouth": contrast_block(arms, "joint", "mouth", BOOT_SEED),
    }
    crop = contrasts["joint_minus_audio"]
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= F1_GAIN_MIN
    )
    drop_i = therapist_index(payloads["joint"])
    subset = {}
    for mode in MODES:
        rows, y_true, y_pred = predictions_kept(payloads[mode], drop_i)
        subset[mode] = arm_summary(mode, rows, y_true, y_pred)
    therapist_contrasts = {
        "joint_minus_audio": contrast_block(subset, "joint", "audio", THERAPIST_SEED),
        "mouth_minus_audio": contrast_block(subset, "mouth", "audio", THERAPIST_SEED),
    }
    joint_fold = payloads["joint"]["folds"][drop_i]
    joint_drop_metrics = fold_metrics(joint_fold["y_true"], joint_fold["proba"])
    therapist = {
        "excluded_test_speaker": THERAPIST_NAME,
        "excluded_clips": joint_drop_metrics["n_test"],
        "excluded_joint_correct": joint_drop_metrics["n_correct"],
        "remaining_folds": 50,
        "remaining_clips": int(subset["joint"]["n_clips"]),
        "arms": {name: public_arm(subset[name]) for name in MODES},
        "contrasts": therapist_contrasts,
        "equation_2_passed": bool(
            therapist_contrasts["joint_minus_audio"]["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and therapist_contrasts["joint_minus_audio"]["macro_f1"]["mean_delta"] >= F1_GAIN_MIN
        ),
        "retrained": False,
        "note": "The 50 scored folds are a rescoring. Training pools still contain the therapist folder.",
    }

    train_speakers = np.load(ARCHIVE, allow_pickle=True)["speakers"].astype(str)
    train_labels = np.load(ARCHIVE, allow_pickle=True)["labels"].astype(str)
    crop_speakers, crop_labels, any_empty = empty_clip_mask(train_speakers, train_labels, speakers)
    if not np.array_equal(crop_speakers, train_speakers) or not np.array_equal(crop_labels, train_labels):
        raise SystemExit("crop archive is not aligned with the training archive")
    empty_scores = {
        mode: rescore_dropped(payloads[mode], crop_speakers, crop_labels, any_empty) for mode in MODES
    }
    empty_scores["clips_removed"] = int(any_empty.sum())
    empty_scores["clips_retained"] = int((~any_empty).sum())

    summary = {
        "architecture": "Place50Encoder",
        "n_params": LOCKED_PARAMS,
        "trained_from_scratch": True,
        "arms_trained_together": list(MODES),
        "environment": stamp,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": F1_GAIN_MIN,
            "boot_seed": BOOT_SEED,
        },
        "equation_2_passed": passed,
        "arms": {name: public_arm(arms[name]) for name in MODES},
        "contrasts": contrasts,
        "therapist_rescore": therapist,
        "empty_clip_rescore": empty_scores,
        "fold_scores": {
            name: {k: arms[name][k] for k in ("fold_accuracy", "fold_macro_f1", "fold_alveolar_to_labial")}
            for name in MODES
        },
    }
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief = {
        "equation_2_passed": passed,
        "arms": summary["arms"],
        "joint_minus_audio": crop,
        "mouth_minus_audio_accuracy": contrasts["mouth_minus_audio"]["speaker_equal_accuracy"],
        "joint_minus_mouth_accuracy": contrasts["joint_minus_mouth"]["speaker_equal_accuracy"],
        "therapist_equation_2_passed": therapist["equation_2_passed"],
        "therapist_joint_minus_audio": therapist_contrasts["joint_minus_audio"],
        "empty_clip_rescore": empty_scores,
        "excluded_joint_correct": therapist["excluded_joint_correct"],
        "excluded_clips": therapist["excluded_clips"],
    }
    print(json.dumps(brief, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = environment()
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    if not args.compare_only:
        modes = MODES if args.arm == "all" else (args.arm,)
        for mode in modes:
            train_mode(mode, args.max_folds, stamp)
    if args.compare_only or (args.arm == "all" and not args.max_folds):
        compare(stamp)


if __name__ == "__main__":
    main()
