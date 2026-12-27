"""Retrain the matched place encoder with empty-crop temporal masking.

The clip-deletion rescore drops 585 clips. This script keeps all 895 clips
and excludes the 691 all-zero 64x64 frames from the depthwise temporal
kernel, Transformer attention, and the masked mean. The audio arm does not
receive the crop, so those frames stay visible to it.

Two label sets are trained, each with the three matched inputs:

  routing    folder bins used by Table 8 (labial includes /M/–/N/)
  purified   place of the phoneme named in the file stem

Seeds, inner splits, normalization, loss, and the 76,719-parameter encoder
match the uniform ablation. Outputs stay under hasil/mask_empty.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
sys.path.insert(0, str(ROOT / "hasil"))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

from expr01_pure_place_cohens_d import phoneme_of  # noqa: E402
from latih_ablasi_seragam import (  # noqa: E402
    ARCHIVE,
    BATCH,
    BOOT_SEED,
    CLASS_TO_ID,
    EPOCHS,
    F1_GAIN_MIN,
    LOCKED_PARAMS,
    LR,
    MODES,
    N_BOOT,
    PATIENCE,
    PLACE_NAMES,
    PLACE_OF_CLASS,
    REFERENCE,
    SEED0,
    WD,
    Place50Encoder,
    class_weights,
    cmvn_seq,
    environment,
    normalize,
    paired,
    run_epoch,
    seed_all,
    softmax,
    split_inner,
)

OUT = ROOT / "hasil" / "mask_empty"
LABEL_SETS = ("routing", "purified")
PURIFIED_PLACE = {"B": 0, "P": 0, "M": 0, "T": 1, "D": 1, "N": 1, "F": 2}
ROUTING_SEED = 20261218
PURIFIED_SEED = 20261219
EXPECTED_EMPTY_FRAMES = 691
EXPECTED_EMPTY_CLIPS = 585
EXPECTED_PURIFIED = {"B": 113, "P": 198, "T": 95, "D": 123, "M": 143, "N": 160, "F": 63}


class MaskedPlace50Encoder(Place50Encoder):
    """Same weights. All-zero crops are dropped before the temporal kernel."""

    def forward(self, acoustic, formants, roi, intra, mask):
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        v = self.visual(roi, intra)
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~mask)
        h = self.norm(h)
        pooled = (h * gate).sum(1) / gate.sum(1).clamp_min(1.0)
        return self.head(pooled)


class MaskPack:
    def __init__(self, ac, fo, roi, intra, lengths, empty, y_place, indices, mode):
        self.ac = ac
        self.fo = fo
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.empty = empty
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
            keep = torch.ones(t, dtype=torch.bool)
        else:
            roi = torch.from_numpy(self.roi[idx, :t].astype(np.float32) / 255.0)
            intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
            keep = torch.from_numpy(~self.empty[idx, :t])
        if int(keep.sum()) < 1:
            raise RuntimeError(f"clip {idx} lost every frame under the empty-crop mask")
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return acoustic, formants, roi, intra, y, keep


def collate_mask(batch):
    ac, fo, roi, intra, ys, keeps = zip(*batch)
    lens = [int(k.shape[0]) for k in keeps]
    t_max, b = max(lens), len(batch)
    a = torch.zeros(b, t_max, 384)
    f = torch.zeros(b, t_max, 7)
    r = torch.zeros(b, t_max, 64, 64)
    io = torch.zeros(b, t_max, 4)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, t in enumerate(lens):
        a[i, :t] = ac[i]
        f[i, :t] = fo[i]
        r[i, :t] = roi[i]
        io[i, :t] = intra[i]
        mask[i, :t] = keeps[i]
    return a, f, r, io, torch.stack(ys), mask


def load_cohort():
    z = np.load(ARCHIVE, allow_pickle=True)
    acoustic = z["acoustic"]
    formants = z["formants"].astype(np.float32)
    roi = z["mouth_roi"]
    intra = z["intra_oral"].astype(np.float32)
    lengths = z["lengths"].astype(np.int32)
    speakers = z["speakers"].astype(str)
    labels = z["labels"].astype(str)
    paths = z["paths"].astype(str)
    y = np.asarray([CLASS_TO_ID[str(c)] for c in labels], dtype=np.int64)
    y_route = PLACE_OF_CLASS[y]
    n, tmax = len(lengths), int(lengths.max())
    flat = roi.reshape(n, roi.shape[1], -1)
    empty = np.zeros((n, tmax), dtype=bool)
    empty[:, : flat.shape[1]] = flat.max(axis=2) == 0
    for i, t in enumerate(lengths):
        empty[i, t:] = False
    letters = []
    in_pair = []
    for path, pair in zip(paths, labels):
        letter, ok = phoneme_of(str(path), str(pair))
        letters.append(letter)
        in_pair.append(ok)
    letters = np.asarray(letters)
    in_pair = np.asarray(in_pair, dtype=bool)
    y_pure = np.asarray([PURIFIED_PLACE[ch] for ch in letters], dtype=np.int64)
    if int(empty.sum()) != EXPECTED_EMPTY_FRAMES:
        raise SystemExit(f"empty frames {int(empty.sum())} != {EXPECTED_EMPTY_FRAMES}")
    if int(empty.any(axis=1).sum()) != EXPECTED_EMPTY_CLIPS:
        raise SystemExit("clips containing an empty frame do not equal 585")
    if any(bool(empty[i, : lengths[i]].all()) for i in range(n)):
        raise SystemExit("a clip is empty on every frame; masking would drop it")
    counts = {ch: int((letters == ch).sum()) for ch in EXPECTED_PURIFIED}
    if counts != EXPECTED_PURIFIED:
        raise SystemExit(f"purified phoneme counts drifted: {counts}")
    return {
        "acoustic": acoustic,
        "formants": formants,
        "roi": roi,
        "intra": intra,
        "lengths": lengths,
        "speakers": speakers,
        "labels": labels,
        "y_pair": y,
        "y_route": y_route,
        "y_pure": y_pure,
        "letters": letters,
        "in_pair": in_pair,
        "empty": empty,
    }


def ledger_path(label_set: str, mode: str) -> Path:
    return OUT / f"{label_set}_{mode}.json"


def read_folds(label_set: str, mode: str, stamp: dict) -> list:
    path = ledger_path(label_set, mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("mode") != mode or payload.get("label_set") != label_set:
        raise SystemExit(f"{path.name} label or mode mismatch")
    return payload.get("folds", [])


def write_folds(label_set: str, mode: str, stamp: dict, folds: list, n_params: int) -> None:
    ledger_path(label_set, mode).write_text(
        json.dumps(
            {
                "mode": mode,
                "label_set": label_set,
                "input": {"audio": "(0, 0, A)", "mouth": "(V, C, 0)", "joint": "(V, C, A)"}[mode],
                "empty_frame_mask": mode != "audio",
                "mask_definition": (
                    "none; the crop is not an input"
                    if mode == "audio"
                    else "all-zero 64x64 frames are excluded from the depthwise kernel, "
                    "Transformer attention, and the masked mean"
                ),
                "trained_from_scratch": True,
                "architecture": "MaskedPlace50Encoder",
                "n_params": int(n_params),
                "outputs": list(PLACE_NAMES),
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_mode(label_set: str, mode: str, max_folds: int, stamp: dict, cohort: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_params = sum(p.numel() for p in MaskedPlace50Encoder().parameters())
    if n_params != LOCKED_PARAMS:
        raise SystemExit(f"encoder drifted: {n_params} parameters, locked count is {LOCKED_PARAMS}")
    y_place = cohort["y_route"] if label_set == "routing" else cohort["y_pure"]
    y_pair = cohort["y_pair"]
    ref = json.loads(Path(REFERENCE).read_text(encoding="utf-8"))["models"]["STTE-k3"]["folds"]
    unique = [str(s) for s in sorted(np.unique(cohort["speakers"]))]
    if max_folds:
        unique = unique[:max_folds]
    if unique != [f["test_speaker"] for f in ref[: len(unique)]]:
        raise SystemExit("speaker order mismatch")
    folds = read_folds(label_set, mode, stamp)
    if len(folds) > len(unique):
        raise SystemExit(f"{label_set}/{mode} ledger has more folds than this run")
    print(f"resume {label_set}/{mode} from {len(folds)} folds on {device}", flush=True)
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths, speakers = cohort["lengths"], cohort["speakers"]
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
        model = MaskedPlace50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=LR, weight_decay=WD)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        w = class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: MaskPack(
            ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx, mode
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), BATCH, True, collate_fn=collate_mask),
            "va": DataLoader(pack(va_idx), BATCH, False, collate_fn=collate_mask),
            "te": DataLoader(pack(test_idx), BATCH, False, collate_fn=collate_mask),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for _ep in range(1, EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, w, device, True, scaler)
            va_loss, _, _ = run_epoch(model, loaders["va"], opt, w, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, _ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{label_set}/{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, w, device, False)
        proba = softmax(logits)
        if not np.array_equal(y_pair[test_idx], np.asarray(ref[fi]["y_true"], np.int64)):
            raise SystemExit(f"fold {fi + 1} pair-label mismatch vs nested ledger")
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        pred = proba.argmax(1)
        elapsed = time.perf_counter() - started
        print(
            f"{label_set}/{mode} fold {fi + 1}/{len(unique)} ep={best_ep} "
            f"acc={float(np.mean(pred == yt)):.4f} {elapsed:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": seed,
                "test_speaker": test_spk,
                "n_test": int(len(test_idx)),
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "selected_epoch": best_ep,
                "n_params": int(n_params),
                "empty_frames_in_test": int(cohort["empty"][test_idx].sum()) if mode != "audio" else 0,
                "y_true": y_place[test_idx].tolist(),
                "y_pair": y_pair[test_idx].tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_folds(label_set, mode, stamp, folds, n_params)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def place_metrics(y_true, proba):
    y_true = np.asarray(y_true, np.int64)
    pred = np.asarray(proba, np.float64).argmax(1)
    alveolar = y_true == 1
    labial = y_true == 0
    labiodental = y_true == 2
    return {
        "place_accuracy": float(np.mean(y_true == pred)),
        "macro_f1": float(
            f1_score(
                y_true,
                pred,
                average="macro",
                labels=[k for k in (0, 1, 2) if np.any(y_true == k)],
                zero_division=0,
            )
        ),
        "alveolar_to_labial": int(np.sum(alveolar & (pred == 0))),
        "n_correct": int(np.sum(y_true == pred)),
        "n_test": int(len(y_true)),
        "place_true": y_true,
        "place_pred": pred,
        "labial_n": int(labial.sum()),
        "alveolar_n": int(alveolar.sum()),
        "labiodental_n": int(labiodental.sum()),
        "labial_recall_n": int(np.sum(labial & (pred == 0))),
        "alveolar_recall_n": int(np.sum(alveolar & (pred == 1))),
        "labiodental_recall_n": int(np.sum(labiodental & (pred == 2))),
    }


def predictions(payload):
    true_all, pred_all, rows = [], [], []
    for fold in payload["folds"]:
        metrics = place_metrics(fold["y_true"], fold["proba"])
        true_all.append(metrics["place_true"])
        pred_all.append(metrics["place_pred"])
        rows.append(metrics)
    return rows, np.concatenate(true_all), np.concatenate(pred_all)


def arm_summary(name, payload):
    rows, y_true, y_pred = predictions(payload)
    acc = np.asarray([r["place_accuracy"] for r in rows], np.float64)
    f1 = np.asarray([r["macro_f1"] for r in rows], np.float64)
    err = np.asarray([r["alveolar_to_labial"] for r in rows], np.float64)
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
        "alveolar_to_labial": int(np.sum((y_true == 1) & (y_pred == 0))),
        "alveolar_n": int((y_true == 1).sum()),
        "alveolar_recall_n": int(np.sum((y_true == 1) & (y_pred == 1))),
        "labial_n": int((y_true == 0).sum()),
        "labial_recall_n": int(np.sum((y_true == 0) & (y_pred == 0))),
        "labiodental_n": int((y_true == 2).sum()),
        "labiodental_recall_n": int(np.sum((y_true == 2) & (y_pred == 2))),
        "fold_accuracy": acc.tolist(),
        "fold_macro_f1": f1.tolist(),
        "fold_alveolar_to_labial": err.astype(int).tolist(),
        "test_speaker": [fold["test_speaker"] for fold in payload["folds"]],
    }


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


def label_audit(cohort) -> dict:
    route, pure, letters, labels = cohort["y_route"], cohort["y_pure"], cohort["letters"], cohort["labels"]
    disagree = route != pure
    mn_n = (labels == "M_N") & (letters == "N")
    return {
        "routing_counts": {PLACE_NAMES[k]: int((route == k).sum()) for k in range(3)},
        "purified_counts": {PLACE_NAMES[k]: int((pure == k).sum()) for k in range(3)},
        "clips_whose_bin_differs": int(disagree.sum()),
        "M_N_folder_N_routed_labial": int(mn_n.sum()),
        "N_routed_labial": int(((letters == "N") & (route == 0)).sum()),
        "P_in_P_F_routed_labiodental": int(((letters == "P") & (route == 2)).sum()),
        "stem_outside_pair_folder": int((~cohort["in_pair"]).sum()),
        "empty_frames": int(cohort["empty"].sum()),
        "clips_with_any_empty_frame": int(cohort["empty"].any(1).sum()),
        "valid_frames": int(cohort["lengths"].sum()),
    }


def compare(stamp: dict, cohort: dict) -> None:
    summary = {
        "architecture": "MaskedPlace50Encoder",
        "n_params": LOCKED_PARAMS,
        "clips_retained": 895,
        "empty_frames_masked_on_mouth_and_joint": EXPECTED_EMPTY_FRAMES,
        "audio_arm_masks_empty_crops": False,
        "label_audit": label_audit(cohort),
        "environment": stamp,
        "label_sets": {},
    }
    for label_set, boot_seed in (("routing", ROUTING_SEED), ("purified", PURIFIED_SEED)):
        payloads, arms = {}, {}
        for mode in MODES:
            payload = json.loads(ledger_path(label_set, mode).read_text(encoding="utf-8"))
            if payload["folds_completed"] != 51:
                raise SystemExit(f"{label_set}/{mode} needs 51 folds")
            payloads[mode] = payload
            arms[mode] = arm_summary(mode, payload)
        speakers = arms["audio"]["test_speaker"]
        for mode in MODES:
            if arms[mode]["test_speaker"] != speakers:
                raise SystemExit(f"{label_set}/{mode} speaker order drifted")
        contrasts = {
            "joint_minus_audio": contrast_block(arms, "joint", "audio", boot_seed),
            "mouth_minus_audio": contrast_block(arms, "mouth", "audio", boot_seed),
            "joint_minus_mouth": contrast_block(arms, "joint", "mouth", boot_seed),
        }
        crop = contrasts["joint_minus_audio"]
        passed = bool(
            crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and crop["macro_f1"]["mean_delta"] >= F1_GAIN_MIN
        )
        summary["label_sets"][label_set] = {
            "boot_seed": boot_seed,
            "n_boot": N_BOOT,
            "equation_2_passed": passed,
            "pass_rule": {
                "contrast": "joint_minus_audio",
                "accuracy_cluster_ci_entirely_above_zero": True,
                "macro_f1_mean_delta_at_least": F1_GAIN_MIN,
            },
            "arms": {name: public_arm(arms[name]) for name in MODES},
            "contrasts": contrasts,
        }
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    brief = {
        "label_audit": summary["label_audit"],
        "routing_equation_2_passed": summary["label_sets"]["routing"]["equation_2_passed"],
        "purified_equation_2_passed": summary["label_sets"]["purified"]["equation_2_passed"],
        "routing_arms": summary["label_sets"]["routing"]["arms"],
        "purified_arms": summary["label_sets"]["purified"]["arms"],
        "routing_joint_minus_audio": summary["label_sets"]["routing"]["contrasts"]["joint_minus_audio"],
        "purified_joint_minus_audio": summary["label_sets"]["purified"]["contrasts"]["joint_minus_audio"],
        "routing_mouth_minus_audio": summary["label_sets"]["routing"]["contrasts"]["mouth_minus_audio"][
            "speaker_equal_accuracy"
        ],
        "purified_mouth_minus_audio": summary["label_sets"]["purified"]["contrasts"]["mouth_minus_audio"][
            "speaker_equal_accuracy"
        ],
    }
    print(json.dumps(brief, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", choices=("routing", "purified", "both"), default="both")
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = environment()
    stamp["empty_crop_mask"] = True
    stamp["encoder"] = "MaskedPlace50Encoder"
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    cohort = load_cohort()
    if not args.compare_only:
        label_sets = LABEL_SETS if args.label == "both" else (args.label,)
        modes = MODES if args.arm == "all" else (args.arm,)
        for label_set in label_sets:
            for mode in modes:
                train_mode(label_set, mode, args.max_folds, stamp, cohort)
    if args.compare_only or (args.label == "both" and args.arm == "all" and not args.max_folds):
        compare(stamp, cohort)


if __name__ == "__main__":
    main()
