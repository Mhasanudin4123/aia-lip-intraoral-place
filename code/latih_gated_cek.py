# -*- coding: utf-8 -*-
"""Two checks of the Table 10 gated mix, plus the learned gate z(t).

1. Clean 50-fold. Equation (11) is retrained after the therapist folder is
   removed from training, inner validation, and testing. Empty frames stay
   in the loss, so z(t) on those frames is a trained quantity.
2. Masked routing. The same gate is retrained while all 895 clips are kept
   and the 691 all-zero crops are removed from the temporal path. The gate
   is computed first. The fused state is then zeroed, so z(t) on an all-zero
   frame receives no loss gradient.

The audio comparator of each protocol is the audio arm already trained
under that protocol. It is not the Table 8 audio arm.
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
from torch.utils.data import DataLoader

import latih_ablasi_seragam as base
import latih_fusi_film_gated as fusion
import latih_mask_empty as masklib
from latih_50fold_tanpa_terapis import assert_clean, roster

OUT = base.ROOT / "hasil" / "gated_cek"
CLEAN_AUDIO = base.ROOT / "hasil" / "ablasi_tanpa_terapis" / "audio.json"
CLEAN_JOINT = base.ROOT / "hasil" / "ablasi_tanpa_terapis" / "joint.json"
MASK_AUDIO = base.ROOT / "hasil" / "mask_empty" / "routing_audio.json"
MASK_JOINT = base.ROOT / "hasil" / "mask_empty" / "routing_joint.json"
CLEAN_BOOT = 20261220
MASK_BOOT = 20261221
THERAPIST = base.THERAPIST_NAME


class MaskedPlace50Gated(fusion.Place50Gated):
    """Equation (11), then the empty-frame temporal mask used in S7."""

    def forward(self, acoustic, formants, roi, intra, mask):
        a = self._acoustic(acoustic, formants)
        v = self.visual(roi, intra)
        gate = torch.sigmoid(self.fuse(torch.cat([a, v], -1)))
        h = self.fuse_norm(gate * a + (1.0 - gate) * v)
        keep = mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * keep
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * keep
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.norm(h)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        return self.head(pooled)


def ledger_path(name: str) -> Path:
    return OUT / f"{name}.json"


def read_folds(name: str, stamp: dict) -> list:
    path = ledger_path(name)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("protocol") != name:
        raise SystemExit(f"{path.name} protocol mismatch")
    return payload.get("folds", [])


def write_folds(name: str, stamp: dict, folds: list, meta: dict) -> None:
    body = {
        "protocol": name,
        "operator": "gated",
        "architecture": meta["architecture"],
        "empty_frames_in_loss": meta["empty_frames_in_loss"],
        "n_params": base.LOCKED_PARAMS,
        "fusion_params": 8192,
        "outputs": list(base.PLACE_NAMES),
        "environment": stamp,
        "folds_completed": len(folds),
        "folds": folds,
    }
    body.update(meta)
    ledger_path(name).write_text(json.dumps(body, indent=2), encoding="utf-8")


def gate_record(model, ac_n, fo_n, roi, io_n, lengths, empty, y_place, indices, device) -> dict:
    """Mean of the 64 gate channels on held-out frames. Larger z weights audio."""
    model.eval()
    sums = {"empty": 0.0, "valid": 0.0, "labial": 0.0, "alveolar": 0.0}
    counts = {"empty": 0, "valid": 0, "labial": 0, "alveolar": 0}
    indices = np.asarray(indices, np.int64)
    with torch.no_grad():
        for start in range(0, len(indices), base.BATCH):
            batch = indices[start : start + base.BATCH]
            lens = [int(lengths[i]) for i in batch]
            t_max = max(lens)
            a = torch.zeros(len(batch), t_max, 384)
            f = torch.zeros(len(batch), t_max, 7)
            r = torch.zeros(len(batch), t_max, 64, 64)
            io = torch.zeros(len(batch), t_max, 4)
            for row, idx in enumerate(batch):
                t = lens[row]
                a[row, :t] = torch.from_numpy(ac_n[idx, :t].astype(np.float32))
                f[row, :t] = torch.from_numpy(fo_n[idx, :t].astype(np.float32))
                r[row, :t] = torch.from_numpy(roi[idx, :t].astype(np.float32) / 255.0)
                io[row, :t] = torch.from_numpy(io_n[idx, :t].astype(np.float32))
            a, f, r, io = [t.to(device) for t in (a, f, r, io)]
            with torch.amp.autocast("cuda", enabled=False):
                hidden_a = model._acoustic(a, f)
                hidden_v = model.visual(r, io)
                z = torch.sigmoid(model.fuse(torch.cat([hidden_a, hidden_v], -1))).mean(-1)
            z = z.float().cpu().numpy()
            for row, idx in enumerate(batch):
                t = lens[row]
                values = z[row, :t]
                is_empty = empty[idx, :t]
                place = int(y_place[idx])
                for value, empty_frame in zip(values, is_empty):
                    value = float(value)
                    if empty_frame:
                        sums["empty"] += value
                        counts["empty"] += 1
                    else:
                        sums["valid"] += value
                        counts["valid"] += 1
                        if place == 0:
                            sums["labial"] += value
                            counts["labial"] += 1
                        elif place == 1:
                            sums["alveolar"] += value
                            counts["alveolar"] += 1
    return {
        "sum_z_empty": sums["empty"],
        "n_empty": counts["empty"],
        "sum_z_valid": sums["valid"],
        "n_valid": counts["valid"],
        "sum_z_labial_valid": sums["labial"],
        "n_labial_valid": counts["labial"],
        "sum_z_alveolar_valid": sums["alveolar"],
        "n_alveolar_valid": counts["alveolar"],
    }


def fit_fold(model, loaders, y_test, device):
    opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    w = loaders["weights"]
    best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
    for ep in range(1, base.EPOCHS + 1):
        base.run_epoch(model, loaders["tr"], opt, w, device, True, scaler)
        va_loss, _, _ = base.run_epoch(model, loaders["va"], opt, w, device, False)
        if va_loss < best_loss - 1e-6:
            best_loss, best_ep, stale = va_loss, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= base.PATIENCE:
                break
    if best_state is None:
        raise SystemExit("fold produced no validation loss")
    model.load_state_dict(best_state)
    _, yt, logits = base.run_epoch(model, loaders["te"], opt, w, device, False)
    if not np.array_equal(yt, loaders["y_place_test"]):
        raise SystemExit("prediction order mismatch")
    proba = base.softmax(logits)
    metrics = base.fold_metrics(y_test, proba)
    return model, metrics, proba, int(best_ep)


def train_clean(stamp: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    fusion.assert_budget("gated")
    acoustic, formants, roi, intra, lengths, speakers, labels, y, y_place = base.load_arrays()
    cohort = masklib.load_cohort()
    empty = cohort["empty"]
    unique, _ = roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    meta = {
        "architecture": "Place50Gated",
        "empty_frames_in_loss": True,
        "therapist_excluded_from_all_splits": True,
        "excluded_clips": 81,
        "retained_speakers": 50,
        "retained_clips": 814,
        "seed_policy": "seed = 42 + zero-based index in the original 51-speaker roster",
        "label_set": "routing",
    }
    folds = read_folds("clean50", stamp)
    print(f"resume clean50 from {len(folds)} folds", flush=True)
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
        if not max_folds:
            assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        w = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx: base.ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, "joint")
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=base.collate),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=base.collate),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=base.collate),
            "weights": w,
            "y_place_test": y_place[test_idx],
        }
        model = fusion.Place50Gated().to(device)
        model, metrics, proba, best_ep = fit_fold(model, loaders, y[test_idx], device)
        gate = gate_record(model, ac_n, fo_n, roi, io_n, lengths, empty, y_place, test_idx, device)
        elapsed = time.perf_counter() - started
        print(
            f"clean50 fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"empty={gate['n_empty']} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "original_roster_index": int(unique.index(test_spk)),
                "test_speaker": test_spk,
                "n_test": metrics["n_test"],
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "therapist_clips_in_train": 0,
                "therapist_clips_in_inner_validation": 0,
                "therapist_clips_in_test": 0,
                "selected_epoch": best_ep,
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": y[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
                "gate": gate,
            }
        )
        write_folds("clean50", stamp, folds, meta)
        del model
        torch.cuda.empty_cache()


def train_masked(stamp: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    n_params = sum(p.numel() for p in MaskedPlace50Gated().parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"masked gate has {n_params} parameters")
    cohort = masklib.load_cohort()
    acoustic = cohort["acoustic"]
    formants = cohort["formants"]
    roi = cohort["roi"]
    intra = cohort["intra"]
    lengths = cohort["lengths"]
    speakers = cohort["speakers"]
    y = cohort["y_pair"]
    y_place = cohort["y_route"]
    empty = cohort["empty"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if len(unique) != 51:
        raise SystemExit("masked run expected 51 speakers")
    if max_folds:
        unique = unique[:max_folds]
    meta = {
        "architecture": "MaskedPlace50Gated",
        "empty_frames_in_loss": False,
        "mask_definition": (
            "the gate is computed on every stored frame; an all-zero crop is then "
            "removed from the depthwise kernel, Transformer attention, and the masked mean"
        ),
        "label_set": "routing",
        "retained_clips": 895,
        "empty_frames": 691,
        "seed_policy": "seed = 42 + zero-based fold index on the 51-speaker roster",
    }
    folds = read_folds("masked_routing", stamp)
    print(f"resume masked_routing from {len(folds)} folds", flush=True)
    for fi, test_spk in enumerate(unique):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = base.SEED0 + fi
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        w = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx: masklib.MaskPack(ac_n, fo_n, roi, io_n, lengths, empty, y_place, idx, "joint")
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=masklib.collate_mask),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=masklib.collate_mask),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=masklib.collate_mask),
            "weights": w,
            "y_place_test": y_place[test_idx],
        }
        model = MaskedPlace50Gated().to(device)
        model, metrics, proba, best_ep = fit_fold(model, loaders, y[test_idx], device)
        gate = gate_record(model, ac_n, fo_n, roi, io_n, lengths, empty, y_place, test_idx, device)
        elapsed = time.perf_counter() - started
        print(
            f"masked fold {fi + 1}/{len(unique)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"empty={gate['n_empty']} {elapsed:.1f}s",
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
                "selected_epoch": best_ep,
                "place_accuracy": metrics["place_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "alveolar_to_labial": metrics["alveolar_to_labial"],
                "n_alveolar": metrics["n_alveolar"],
                "y_true": y[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
                "gate": gate,
            }
        )
        write_folds("masked_routing", stamp, folds, meta)
        del model
        torch.cuda.empty_cache()


def place_labels(y_true, proba):
    """Accept either pair ids or place ids. Pair ids are mapped once."""
    y_true = np.asarray(y_true, np.int64)
    proba = np.asarray(proba, np.float64)
    if y_true.size and int(y_true.max()) > 2:
        y_true = base.PLACE_OF_CLASS[y_true]
    return y_true, proba.argmax(1)


def load_arm(path: Path, expected: int):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["folds_completed"] != expected:
        raise SystemExit(f"{path.name} has {payload['folds_completed']} folds, expected {expected}")
    rows = []
    true_all, pred_all = [], []
    for fold in payload["folds"]:
        row = dict(fold)
        y_true, y_pred = place_labels(fold["y_true"], fold["proba"])
        if "place_accuracy" not in row:
            row["place_accuracy"] = float(np.mean(y_true == y_pred))
            row["macro_f1"] = float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    labels=[k for k in (0, 1, 2) if np.any(np.asarray(y_true) == k)],
                    zero_division=0,
                )
            )
            row["alveolar_to_labial"] = int(np.sum((y_true == 1) & (y_pred == 0)))
            row["n_alveolar"] = int((y_true == 1).sum())
        rows.append(row)
        true_all.append(y_true)
        pred_all.append(y_pred)
    return base.arm_summary(path.stem, rows, np.concatenate(true_all), np.concatenate(pred_all))


def paper_row(block: dict, kind: str) -> dict:
    if kind == "accuracy":
        return {
            "points": round(float(block["mean_delta"]) * 100, 2),
            "d": round(float(block["cohens_d"]), 2),
            "p": round(float(block["wilcoxon_p"]), 3),
            "ci_points": [round(float(x) * 100, 2) for x in block["cluster_ci_95"]],
        }
    if kind == "f1":
        return {
            "mean_delta": round(float(block["mean_delta"]), 3),
            "d": round(float(block["cohens_d"]), 2),
            "p": round(float(block["wilcoxon_p"]), 3),
            "ci": [round(float(x), 3) for x in block["cluster_ci_95"]],
        }
    return {
        "mean_delta": round(float(block["mean_delta"]), 3),
        "d": round(float(block["cohens_d"]), 2),
        "p": round(float(block["wilcoxon_p"]), 3),
        "ci": [round(float(x), 3) for x in block["cluster_ci_95"]],
        "ci_entirely_above_zero": bool(block["ci_entirely_above_zero"]),
        "n_folds": int(block["n_folds"]),
    }


def arm_paper(arm: dict) -> dict:
    return {
        "fold_mean_pct": round(arm["speaker_equal_accuracy"] * 100, 2),
        "sd_pct": round(arm["speaker_equal_accuracy_sd"] * 100, 2),
        "pooled_pct": round(arm["pooled_accuracy"] * 100, 2),
        "fold_macro_f1": round(arm["speaker_equal_macro_f1"], 3),
        "pooled_macro_f1": round(arm["pooled_macro_f1"], 3),
        "alveolar_to_labial": f"{arm['alveolar_to_labial']}/{arm['alveolar_n']}",
        "n_clips": arm["n_clips"],
        "n_correct": arm["n_correct"],
    }


def equation_2(versus_audio: dict) -> bool:
    return bool(
        versus_audio["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and versus_audio["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )


def contrast_protocol(name: str, audio_path: Path, joint_path: Path, boot: int, expected: int) -> dict:
    payload = json.loads(ledger_path(name).read_text(encoding="utf-8"))
    if payload["folds_completed"] != expected:
        raise SystemExit(f"{name} has {payload['folds_completed']} folds, expected {expected}")
    y_true, y_pred = base.predictions(payload)
    gated = base.arm_summary(name, payload["folds"], y_true, y_pred)
    audio = load_arm(audio_path, expected)
    concat = load_arm(joint_path, expected)
    if gated["test_speaker"] != audio["test_speaker"] or gated["test_speaker"] != concat["test_speaker"]:
        raise SystemExit(f"{name} is not paired with its audio and concatenation ledgers")
    versus_audio = base.contrast_block({"gated": gated, "audio": audio}, "gated", "audio", boot)
    versus_concat = base.contrast_block({"gated": gated, "concat": concat}, "gated", "concat", boot)
    return {
        "equation_2_passed": equation_2(versus_audio),
        "boot_seed": boot,
        "empty_frames_in_loss": payload["empty_frames_in_loss"],
        "arm": arm_paper(gated),
        "versus_audio": {
            "accuracy": paper_row(versus_audio["speaker_equal_accuracy"], "accuracy"),
            "macro_f1": paper_row(versus_audio["macro_f1"], "f1"),
            "alveolar_to_labial": paper_row(versus_audio["alveolar_to_labial"], "count"),
        },
        "versus_concatenation": {
            "accuracy": paper_row(versus_concat["speaker_equal_accuracy"], "accuracy"),
            "macro_f1": paper_row(versus_concat["macro_f1"], "f1"),
        },
        "gate": gate_summary(
            payload["folds"],
            boot + 2,
            boot + 4,
            payload["empty_frames_in_loss"],
        ),
    }


def mean_or_none(total: float, count: int):
    if count <= 0:
        return None
    return total / count


def gate_summary(folds: list, empty_boot: int, place_boot: int, trained_on_empty: bool) -> dict:
    empty_z, valid_z, labial_z, alveolar_z = [], [], [], []
    n_empty = n_valid = n_labial = n_alveolar = 0
    sum_empty = sum_valid = sum_labial = sum_alveolar = 0.0
    for fold in folds:
        g = fold["gate"]
        n_empty += g["n_empty"]
        n_valid += g["n_valid"]
        n_labial += g["n_labial_valid"]
        n_alveolar += g["n_alveolar_valid"]
        sum_empty += g["sum_z_empty"]
        sum_valid += g["sum_z_valid"]
        sum_labial += g["sum_z_labial_valid"]
        sum_alveolar += g["sum_z_alveolar_valid"]
        if g["n_empty"] > 0 and g["n_valid"] > 0:
            empty_z.append(g["sum_z_empty"] / g["n_empty"])
            valid_z.append(g["sum_z_valid"] / g["n_valid"])
        if g["n_labial_valid"] > 0 and g["n_alveolar_valid"] > 0:
            labial_z.append(g["sum_z_labial_valid"] / g["n_labial_valid"])
            alveolar_z.append(g["sum_z_alveolar_valid"] / g["n_alveolar_valid"])
    empty_contrast = base.paired(empty_z, valid_z, empty_boot) if len(empty_z) >= 2 else None
    place_contrast = base.paired(labial_z, alveolar_z, place_boot) if len(labial_z) >= 2 else None
    return {
        "definition": (
            "z is the mean of the 64 logistic channels. A larger value weights the "
            "acoustic state. A smaller value weights the visual state."
        ),
        "evaluated_on": "held-out fold, FP32",
        "empty_frame_gate_receives_loss_gradient": bool(trained_on_empty),
        "frame_weighted_mean_z": {
            "empty": round(sum_empty / n_empty, 4),
            "valid": round(sum_valid / n_valid, 4),
            "labial_valid": round(sum_labial / n_labial, 4),
            "alveolar_valid": round(sum_alveolar / n_alveolar, 4),
        },
        "n_frames": {
            "empty": n_empty,
            "valid": n_valid,
            "labial_valid": n_labial,
            "alveolar_valid": n_alveolar,
        },
        "folds_in_empty_contrast": len(empty_z),
        "folds_in_place_contrast": len(labial_z),
        "empty_boot_seed": empty_boot,
        "place_boot_seed": place_boot,
        "empty_minus_valid": None if empty_contrast is None else paper_row(empty_contrast, "gate"),
        "labial_minus_alveolar_valid": None if place_contrast is None else paper_row(place_contrast, "gate"),
    }


def compare(stamp: dict) -> None:
    summary = {
        "analysis": "gated_mix_under_clean_50_fold_and_empty_frame_masking",
        "definition_z": (
            "Equation (11). z(t) is feature-wise. Reported means average the 64 channels, "
            "then the frames. Labial and alveolar are the routing bins of the training label."
        ),
        "environment": stamp,
        "clean50": contrast_protocol("clean50", CLEAN_AUDIO, CLEAN_JOINT, CLEAN_BOOT, 50),
        "masked_routing": contrast_protocol("masked_routing", MASK_AUDIO, MASK_JOINT, MASK_BOOT, 51),
    }
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief = {
        name: {
            "equation_2_passed": summary[name]["equation_2_passed"],
            "arm": summary[name]["arm"],
            "versus_audio": summary[name]["versus_audio"],
            "versus_concatenation": summary[name]["versus_concatenation"],
            "gate": summary[name]["gate"],
        }
        for name in ("clean50", "masked_routing")
    }
    print(json.dumps(brief, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("clean", "masked", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("refusing to train the gated checks on CPU")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = base.environment()
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    if not args.compare_only:
        if args.protocol in ("clean", "all"):
            train_clean(stamp, args.max_folds)
        if args.protocol in ("masked", "all"):
            train_masked(stamp, args.max_folds)
    if args.compare_only or (args.protocol == "all" and not args.max_folds):
        compare(stamp)


if __name__ == "__main__":
    main()
