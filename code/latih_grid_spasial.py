"""Matched encoder with the 1x1 visual pool replaced by a 4x4 grid.

The locked Place50 stem convolves a 64x64 frame to an 8x8x8 map and then
applies AdaptiveAvgPool2d((1, 1)). This arm keeps those convolutions and
pools the 8x8 map to 4x4, so each cell is a 2x2 block. A 6x6 pool is not
used: 6 does not divide 8, and the bins would be unequal. The 128 grid
units and the 8-dimensional ratio projection are mapped, bias-free, to the
same 64-dimensional visual state. Audio, mouth, and joint are trained from
scratch on the 51-fold protocol of the matched ablation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
sys.path.insert(0, str(ROOT / "hasil"))

import latih_ablasi_seragam as base  # noqa: E402

OUT = ROOT / "hasil" / "grid_spasial"
PRIOR = ROOT / "hasil" / "ablasi_seragam"
GRID = 4
BOOT_SEED = 20261227
PRIOR_SEED = 20261228
MODES = base.MODES


class GridVisualStem(nn.Module):
    """Frame-wise mouth stem. The spatial map stays a 4x4 grid."""

    def __init__(self, d_model: int = 64, grid: int = GRID):
        super().__init__()
        self.grid = grid
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 4, 5, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.GELU(),
            nn.Conv2d(4, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.intra = nn.Linear(4, 8, bias=False)
        self.proj = nn.Linear(8 * grid * grid + 8, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, roi, intra):
        b, t, _, _ = roi.shape
        feat = self.cnn(roi.reshape(b * t, 1, roi.shape[-2], roi.shape[-1]).float())
        if tuple(feat.shape[-2:]) != (8, 8):
            raise RuntimeError(f"visual map {tuple(feat.shape)} is not 8x8")
        grid = self.pool(feat)
        if tuple(grid.shape[-2:]) != (self.grid, self.grid):
            raise RuntimeError(f"pooled grid {tuple(grid.shape)} is not {self.grid}x{self.grid}")
        visual = grid.flatten(1).view(b, t, -1)
        return self.norm(self.proj(torch.cat([visual, self.intra(intra)], dim=-1)))


class Place50GridEncoder(nn.Module):
    """Place50Encoder with GridVisualStem in place of the 1x1 visual pool."""

    def __init__(self):
        super().__init__()
        d = base.D if hasattr(base, "D") else 64
        self.whisper_proj = nn.Linear(384, 32, bias=False)
        self.formant_proj = nn.Linear(7, 16, bias=False)
        self.audio_fuse = nn.Linear(48, d, bias=False)
        self.audio_norm = nn.LayerNorm(d)
        self.visual = GridVisualStem(d, GRID)
        self.fuse = nn.Linear(2 * d, d, bias=False)
        self.fuse_norm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=4, dim_feedforward=d, dropout=0.1,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.dw = nn.Conv1d(d, d, kernel_size=7, padding=3, groups=d, bias=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 3)

    def forward(self, acoustic, formants, roi, intra, mask):
        audio = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        visual = self.visual(roi, intra)
        hidden = self.fuse_norm(self.fuse(torch.cat([audio, visual], -1)))
        hidden = hidden + self.dw(hidden.transpose(1, 2)).transpose(1, 2)
        hidden = self.encoder(hidden, src_key_padding_mask=~mask)
        hidden = self.norm(hidden)
        weight = mask.float().unsqueeze(-1)
        pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1.0)
        return self.head(pooled)


def parameter_count() -> int:
    return sum(p.numel() for p in Place50GridEncoder().parameters())


def present_balanced(y_true, y_pred) -> float:
    recalls = []
    for label in (0, 1, 2):
        mask = np.asarray(y_true) == label
        if np.any(mask):
            recalls.append(float(np.mean(np.asarray(y_pred)[mask] == label)))
    if not recalls:
        raise RuntimeError("fold has no place labels")
    return float(np.mean(recalls))


def ledger_path(mode: str) -> Path:
    return OUT / f"{mode}.json"


def read_folds(mode: str, stamp: dict) -> list:
    path = ledger_path(mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("environment", {}).get("torch") != stamp["torch"]:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    if payload.get("environment", {}).get("feature_archive_sha256") != stamp["feature_archive_sha256"]:
        raise SystemExit(f"{path.name} does not match the feature archive")
    if payload.get("grid") != GRID:
        raise SystemExit(f"{path.name} is not the {GRID}x{GRID} grid")
    return payload.get("folds", [])


def write_folds(mode: str, stamp: dict, folds: list, n_params: int) -> None:
    ledger_path(mode).write_text(
        json.dumps(
            {
                "mode": mode,
                "grid": GRID,
                "architecture": "Place50GridEncoder",
                "spatial_pool": f"AdaptiveAvgPool2d(({GRID}, {GRID})) on the 8x8x8 map",
                "n_params": int(n_params),
                "trained_from_scratch": True,
                "environment": stamp,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_mode(mode: str, max_folds: int, stamp: dict, n_params: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acoustic, formants, roi, intra, lengths, speakers, _labels, y, y_place = base.load_arrays()
    ref = json.loads(Path(base.REFERENCE).read_text(encoding="utf-8"))["models"]["STTE-k3"]["folds"]
    unique = [str(s) for s in sorted(np.unique(speakers))]
    if max_folds:
        unique = unique[:max_folds]
    if unique != [f["test_speaker"] for f in ref[: len(unique)]]:
        raise SystemExit("speaker order mismatch")
    folds = read_folds(mode, stamp)
    print(f"resume {mode} from {len(folds)} folds on {device}", flush=True)
    for fi, test_spk in enumerate(unique):
        if fi < len(folds):
            continue
        started = base.time.perf_counter()
        seed = base.SEED0 + fi
        base.seed_all(seed)
        test_idx = np.flatnonzero(speakers == test_spk)
        pool = np.flatnonzero(speakers != test_spk)
        tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = Place50GridEncoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: base.ModePack(ac_n, fo_n, roi, io_n, lengths, y_place, idx, mode)
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=base.collate),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=base.collate),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=base.collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for _ep in range(1, base.EPOCHS + 1):
            base.run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = base.run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, _ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = base.run_epoch(model, loaders["te"], opt, weights, device, False)
        proba = base.softmax(logits)
        if not np.array_equal(y[test_idx], np.asarray(ref[fi]["y_true"], np.int64)):
            raise SystemExit(f"fold {fi + 1} label mismatch")
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"fold {fi + 1} prediction order mismatch")
        metrics = base.fold_metrics(y[test_idx], proba)
        metrics["balanced_accuracy"] = present_balanced(metrics["place_true"], metrics["place_pred"])
        elapsed = base.time.perf_counter() - started
        print(
            f"{mode} fold {fi + 1}/{len(unique)} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"bal={metrics['balanced_accuracy']:.4f} "
            f"alv2lab={metrics['alveolar_to_labial']}/{metrics['n_alveolar']} {elapsed:.1f}s",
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
                "balanced_accuracy": metrics["balanced_accuracy"],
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


def arm_from(payload):
    true_all, pred_all = [], []
    acc, f1, bal, err = [], [], [], []
    for fold in payload["folds"]:
        metrics = base.fold_metrics(fold["y_true"], fold["proba"])
        true_all.append(metrics["place_true"])
        pred_all.append(metrics["place_pred"])
        acc.append(metrics["place_accuracy"])
        f1.append(metrics["macro_f1"])
        bal.append(present_balanced(metrics["place_true"], metrics["place_pred"]))
        err.append(metrics["alveolar_to_labial"])
    y_true = np.concatenate(true_all)
    y_pred = np.concatenate(pred_all)
    return {
        "test_speaker": [fold["test_speaker"] for fold in payload["folds"]],
        "fold_accuracy": np.asarray(acc, np.float64),
        "fold_macro_f1": np.asarray(f1, np.float64),
        "fold_balanced_accuracy": np.asarray(bal, np.float64),
        "fold_alveolar_to_labial": np.asarray(err, np.float64),
        "y_true": y_true,
        "y_pred": y_pred,
        "speaker_equal_accuracy": float(np.mean(acc)),
        "speaker_equal_accuracy_sd": float(np.std(acc, ddof=1)),
        "speaker_equal_macro_f1": float(np.mean(f1)),
        "balanced_accuracy": float(np.mean(bal)),
        "pooled_accuracy": float(np.mean(y_true == y_pred)),
        "alveolar_to_labial": int(np.sum((y_true == 1) & (y_pred == 0))),
        "alveolar_n": int(np.sum(y_true == 1)),
    }


def public_contrast(block):
    out = {}
    for key, row in block.items():
        out[key] = {
            "mean_delta": row["mean_delta"],
            "cohens_d": row["cohens_d"],
            "wilcoxon_p": row["wilcoxon_p"],
            "cluster_ci_95": row["cluster_ci_95"],
        }
    return out


def compare(n_params: int, stamp: dict) -> None:
    arms = {}
    for mode in MODES:
        payload = json.loads(ledger_path(mode).read_text(encoding="utf-8"))
        if payload["folds_completed"] != 51:
            raise SystemExit(f"{mode} needs 51 folds")
        arms[mode] = arm_from(payload)
    speakers = arms["audio"]["test_speaker"]
    for mode in MODES:
        if arms[mode]["test_speaker"] != speakers:
            raise SystemExit(f"{mode} speaker order drifted")
    contrasts = {
        "joint_minus_audio": base.contrast_block(
            {
                "joint": arms["joint"],
                "audio": arms["audio"],
            },
            "joint",
            "audio",
            BOOT_SEED,
        )
    }
    # balanced accuracy is not in contrast_block's keys; pair it directly
    contrasts["joint_minus_audio"]["balanced_accuracy"] = base.paired(
        arms["joint"]["fold_balanced_accuracy"], arms["audio"]["fold_balanced_accuracy"], BOOT_SEED
    )
    crop = contrasts["joint_minus_audio"]
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    prior = {}
    for mode in ("audio", "joint"):
        payload = json.loads((PRIOR / f"{mode}.json").read_text(encoding="utf-8"))
        prior[mode] = arm_from(payload)
        if prior[mode]["test_speaker"] != speakers:
            raise SystemExit(f"published {mode} arm is not in this fold order")
    versus_table8 = base.paired(arms["joint"]["fold_accuracy"], prior["joint"]["fold_accuracy"], PRIOR_SEED)
    versus_table8_f1 = base.paired(arms["joint"]["fold_macro_f1"], prior["joint"]["fold_macro_f1"], PRIOR_SEED)
    summary = {
        "architecture": "Place50GridEncoder",
        "grid": GRID,
        "n_params": n_params,
        "locked_matched_encoder_params": base.LOCKED_PARAMS,
        "equation_2_passed": passed,
        "boot_seed": BOOT_SEED,
        "prior_seed": PRIOR_SEED,
        "arms": {
            mode: {
                "speaker_equal_accuracy": arms[mode]["speaker_equal_accuracy"],
                "speaker_equal_accuracy_sd": arms[mode]["speaker_equal_accuracy_sd"],
                "pooled_accuracy": arms[mode]["pooled_accuracy"],
                "speaker_equal_macro_f1": arms[mode]["speaker_equal_macro_f1"],
                "balanced_accuracy": arms[mode]["balanced_accuracy"],
                "alveolar_to_labial": arms[mode]["alveolar_to_labial"],
                "alveolar_n": arms[mode]["alveolar_n"],
            }
            for mode in MODES
        },
        "joint_minus_audio": public_contrast(contrasts["joint_minus_audio"]),
        "grid_joint_minus_table8_joint_accuracy": public_contrast({"accuracy": versus_table8, "macro_f1": versus_table8_f1}),
        "environment": {k: stamp[k] for k in ("python", "torch", "cuda_device", "feature_archive_sha256")},
    }
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    model = Place50GridEncoder()
    n_params = sum(p.numel() for p in model.parameters())
    with torch.no_grad():
        logits = model(
            torch.zeros(2, 3, 384),
            torch.zeros(2, 3, 7),
            torch.zeros(2, 3, 64, 64),
            torch.zeros(2, 3, 4),
            torch.ones(2, 3, dtype=torch.bool),
        )
    if tuple(logits.shape) != (2, 3):
        raise SystemExit(f"unexpected logits {tuple(logits.shape)}")
    if any(isinstance(module, nn.AdaptiveAvgPool2d) and module.output_size == (1, 1) for module in model.modules()):
        raise SystemExit("1x1 pool is still present")
    print(f"grid={GRID} params={n_params} locked_stem={base.LOCKED_PARAMS} delta={n_params - base.LOCKED_PARAMS}", flush=True)
    if args.check:
        return
    stamp = base.environment()
    stamp["grid"] = GRID
    stamp["architecture"] = "Place50GridEncoder"
    (OUT / "lingkungan.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
    if not args.compare:
        for mode in args.modes:
            train_mode(mode, args.max_folds, stamp, n_params)
    if args.compare or args.max_folds == 0:
        ready = all(ledger_path(mode).is_file() and json.loads(ledger_path(mode).read_text(encoding="utf-8")).get("folds_completed") == 51 for mode in MODES)
        if ready:
            compare(n_params, stamp)


if __name__ == "__main__":
    main()
