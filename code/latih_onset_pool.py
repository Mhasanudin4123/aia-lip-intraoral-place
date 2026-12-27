"""Onset-anchored gated attention pooling for the matched place encoder.

Locked before any fold of this run is scored. Equation (2) is unchanged:
the joint-minus-audio accuracy interval must lie entirely above zero, and
mean fold macro-F1 must rise by at least 0.05.

Section 5.6 records that every place head ends in a uniform masked mean.
This run replaces that mean with gated attention and a learnable bias on
the first four stored frames (0-80 ms). Concatenation in Equation (8) stays.
Cross-modal attention is not trained here: it is a fusion operator, and
mixing it with the pool would hide which change moved the score.

The audio arm is retrained with the same pool. Equation (2) asks whether
the crop adds place under one architecture. Freezing the Table 8 audio arm
would compare two pools.

Mouth and joint arms keep the Table 8 stem mask: an all-zero crop does not
enter either convolution. The audio arm never receives the crop and keeps
every stored frame.

Bootstrap seed, chosen with the rule before scoring:
  20261235  Task A, clean 50-fold cohort, onset-anchored pool
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_mask_empty import EXPECTED_EMPTY_CLIPS, EXPECTED_EMPTY_FRAMES, load_cohort
from latih_mask_utama import collate_mask
from loso51_two_stage_place50_arm import Place50Encoder

ROOT = base.ROOT
OUT = ROOT / "hasil" / "onset_pool"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
BOOT_SEED = 20261235
ONSET_FRAMES = 4
MODES = ("audio", "mouth", "joint")
D = 64


class OnsetAnchoredPool(nn.Module):
    """Gated attention with a learnable bias on stored frames 0-80 ms."""

    def __init__(self, dim: int = D, onset_frames: int = ONSET_FRAMES):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.score = nn.Linear(dim, 1, bias=False)
        self.onset_bias = nn.Parameter(torch.zeros(1))
        self.onset_frames = int(onset_frames)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor):
        if valid_mask.dtype != torch.bool:
            raise RuntimeError("valid mask must be boolean")
        logits = self.score(torch.tanh(self.proj(h.float()))).squeeze(-1)
        steps = torch.arange(h.size(1), device=h.device)
        onset = (steps < self.onset_frames).unsqueeze(0)
        logits = logits + self.onset_bias.float() * onset.to(dtype=logits.dtype)
        logits = logits.masked_fill(~valid_mask, torch.finfo(logits.dtype).min)
        alpha = torch.softmax(logits, dim=1)
        pooled = torch.bmm(alpha.unsqueeze(1), h.float()).squeeze(1).to(dtype=h.dtype)
        onset_valid = onset & valid_mask
        onset_mass = (alpha * onset_valid.to(dtype=alpha.dtype)).sum(1)
        return pooled, alpha, onset_mass


class OnsetPoolPlace50Encoder(Place50Encoder):
    """Matched trunk. The masked mean is replaced by onset-anchored pooling."""

    def __init__(self):
        super().__init__()
        self.pool = OnsetAnchoredPool(D, ONSET_FRAMES)

    def encode(self, acoustic, formants, roi, intra, visual_mask, stem_mask_empty: bool):
        if visual_mask.dtype != torch.bool:
            raise RuntimeError("visual mask must be boolean")
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        if stem_mask_empty:
            b, t, h, w = roi.shape
            flat = visual_mask.reshape(-1)
            v = a.new_zeros(b, t, a.shape[-1])
            if bool(flat.any()):
                roi_v = roi.reshape(b * t, h, w)[flat].unsqueeze(1)
                intra_v = intra.reshape(b * t, intra.shape[-1])[flat].unsqueeze(1)
                coded = self.visual(roi_v, intra_v).squeeze(1).to(dtype=a.dtype)
                idx = flat.nonzero(as_tuple=False).squeeze(1)
                v = v.reshape(b * t, a.shape[-1]).index_copy(0, idx, coded).view(b, t, a.shape[-1])
        else:
            v = self.visual(roi, intra)
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = visual_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~visual_mask)
        h = self.norm(h)
        pooled, alpha, onset_mass = self.pool(h, visual_mask)
        return pooled, alpha, onset_mass

    def forward(self, acoustic, formants, roi, intra, visual_mask, stem_mask_empty: bool = True):
        pooled, _alpha, _mass = self.encode(
            acoustic, formants, roi, intra, visual_mask, stem_mask_empty
        )
        return self.head(pooled)


class ArmPack:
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


def n_params() -> int:
    return sum(p.numel() for p in OnsetPoolPlace50Encoder().parameters())


def empty_audit(cohort: dict) -> dict:
    empty = cohort["empty"]
    speakers = cohort["speakers"]
    lengths = cohort["lengths"]
    ther = speakers == THERAPIST
    if int(empty.sum()) != EXPECTED_EMPTY_FRAMES:
        raise SystemExit(f"empty frames {int(empty.sum())} != {EXPECTED_EMPTY_FRAMES}")
    if int(empty.any(1).sum()) != EXPECTED_EMPTY_CLIPS:
        raise SystemExit("clips containing an empty frame do not equal 585")
    retained = ~ther
    first4 = empty[:, :ONSET_FRAMES]
    no_valid_onset = 0
    empty_at_0 = 0
    for i in np.flatnonzero(retained):
        t = int(lengths[i])
        k = min(ONSET_FRAMES, t)
        if not bool((~empty[i, :k]).any()):
            no_valid_onset += 1
        if t > 0 and bool(empty[i, 0]):
            empty_at_0 += 1
    return {
        "valid_frames": int(lengths.sum()),
        "empty_frames": int(empty.sum()),
        "clips_with_an_empty_frame": int(empty.any(1).sum()),
        "therapist_clips": int(ther.sum()),
        "retained_clips": int(retained.sum()),
        "retained_empty_frames": int(empty[retained].sum()),
        "retained_empty_at_frame0": int(empty_at_0),
        "retained_empty_in_first4": int(first4[retained].sum()),
        "retained_clips_with_no_valid_onset_frame": int(no_valid_onset),
        "retained_length_median": float(np.median(lengths[retained])),
        "retained_length_max": int(lengths[retained].max()),
    }


def ledger_path(mode: str) -> Path:
    return OUT / f"taskA_{mode}.json"


def read_folds(path: Path, mode: str) -> list:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("cohort") != "taskA" or payload.get("mode") != mode:
        raise SystemExit(f"{path.name} cohort or mode mismatch")
    if payload.get("pooling") != "onset_anchored_gated_attention":
        raise SystemExit(f"{path.name} used a different pool")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    return payload.get("folds", [])


def write_folds(path: Path, mode: str, folds: list, params: int) -> None:
    path.write_text(
        json.dumps(
            {
                "cohort": "taskA",
                "mode": mode,
                "pooling": "onset_anchored_gated_attention",
                "onset_window": "first four stored frames, 0-80 ms",
                "fusion": "concatenation",
                "empty_frame_rule": "stem_and_temporal" if mode != "audio" else "none",
                "audio_arm_retrained": True,
                "architecture": "OnsetPoolPlace50Encoder",
                "n_params": int(params),
                "torch": REQUIRED_TORCH,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


@torch.no_grad()
def score_loader(model, loader, device, stem_mask_empty: bool):
    model.eval()
    logits_all, y_all, mass_all = [], [], []
    use_amp = device.type == "cuda"
    for a, f, r, io, y, mask in loader:
        a, f, r, io, y, mask = [t.to(device, non_blocking=True) for t in (a, f, r, io, y, mask)]
        with torch.amp.autocast("cuda", enabled=use_amp):
            pooled, _alpha, onset_mass = model.encode(a, f, r, io, mask, stem_mask_empty)
            logits = model.head(pooled)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
        mass_all.append(onset_mass.detach().float().cpu().numpy())
    return np.concatenate(y_all), np.concatenate(logits_all), np.concatenate(mass_all)


def train_arm(mode: str, y_place: np.ndarray, cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    params = n_params()
    speakers = cohort["speakers"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    path = ledger_path(mode)
    folds = read_folds(path, mode)
    print(f"resume taskA/{mode} from {len(folds)} folds params={params}", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
    stem_mask_empty = mode != "audio"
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
            taska.assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
        )
        model = OnsetPoolPlace50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: ArmPack(
            ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx, mode
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_mask, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_mask, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_mask, pin_memory=True),
        }

        def epoch(loader, train):
            model.train(train)
            total, n = 0.0, 0
            for a, f, r, io, y, mask in loader:
                a, f, r, io, y, mask = [t.to(device, non_blocking=True) for t in (a, f, r, io, y, mask)]
                with torch.amp.autocast("cuda", enabled=True):
                    logits = model(a, f, r, io, mask, stem_mask_empty)
                    loss = F.cross_entropy(logits, y, weight=weights.to(device))
                if train:
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                total += float(loss.item()) * len(y)
                n += len(y)
            return total / max(n, 1)

        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            epoch(loaders["tr"], True)
            va_loss = epoch(loaders["va"], False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"taskA/{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        yt, logits, onset_mass = score_loader(model, loaders["te"], device, stem_mask_empty)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"taskA/{mode} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"taskA/{mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"onset_mass={float(onset_mass.mean()):.3f} {elapsed:.1f}s",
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
                "n_params": int(params),
                "onset_bias": float(model.pool.onset_bias.detach().cpu()),
                "onset_mass_mean": float(onset_mass.mean()),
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
        write_folds(path, mode, folds, params)
        del model
        torch.cuda.empty_cache()


def arm_from_rows(name: str, rows: list) -> dict:
    true_all = [np.asarray(r["y_true"], np.int64) for r in rows]
    pred_all = [np.asarray(r["y_pred"], np.int64) for r in rows]
    packed = []
    for row, yt, yp in zip(rows, true_all, pred_all):
        metrics = taska.fold_metrics(yt, yp)
        if abs(metrics["place_accuracy"] - float(row["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{name} fold {row['fold']} accuracy does not match stored labels")
        packed.append({**row, **metrics})
    block = taska.arm_block(name, packed, np.concatenate(true_all), np.concatenate(pred_all))
    block["onset_mass_mean"] = float(np.mean([r["onset_mass_mean"] for r in rows]))
    block["onset_bias_mean"] = float(np.mean([r["onset_bias"] for r in rows]))
    return block


def compare(audit: dict) -> dict:
    rows = {}
    for mode in MODES:
        payload = json.loads(ledger_path(mode).read_text(encoding="utf-8"))
        if payload.get("folds_completed") != 50:
            raise SystemExit(f"taskA/{mode} needs 50 folds")
        rows[mode] = payload["folds"]
    arms = {name: arm_from_rows(name, rows[name]) for name in MODES}
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"taskA/{mode} speaker order drifted")
        if THERAPIST in arms[mode]["test_speaker"]:
            raise SystemExit(f"taskA/{mode} still tests the therapist folder")
    crop = taska.contrast(arms, "joint", "audio", BOOT_SEED)
    mouth_gap = taska.contrast(arms, "mouth", "audio", BOOT_SEED)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": "clean_50_fold_taskA_onset_anchored_pool",
        "cohort": "taskA",
        "pooling": "onset_anchored_gated_attention",
        "onset_window": "first four stored frames, 0-80 ms",
        "fusion": "concatenation",
        "audio_arm_retrained": True,
        "boot_seed": BOOT_SEED,
        "equation_2_passed": passed,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": base.F1_GAIN_MIN,
            "boot_seed": BOOT_SEED,
            "n_boot": base.N_BOOT,
            "applied_to_folds": 50,
            "rule_changed_after_seeing_results": False,
        },
        "empty_audit": audit,
        "n_params": n_params(),
        "arms": {
            name: {**taska.public(arms[name]), "onset_mass_mean": arms[name]["onset_mass_mean"], "onset_bias_mean": arms[name]["onset_bias_mean"]}
            for name in MODES
        },
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
    }
    summary["paper_rounding"] = taska.paper_numbers(
        {
            "arms": summary["arms"],
            "contrasts": summary["contrasts"],
            "equation_2_passed": passed,
        }
    )
    (OUT / "taskA_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"equation_2_passed": passed, "paper_rounding": summary["paper_rounding"]}, indent=2), flush=True)
    return summary


def check_model(cohort: dict) -> None:
    audit = empty_audit(cohort)
    model = OnsetPoolPlace50Encoder()
    params = sum(p.numel() for p in model.parameters())
    base_params = sum(p.numel() for p in Place50Encoder().parameters())
    holders = np.flatnonzero(cohort["empty"].any(1) & (cohort["speakers"] != THERAPIST))[:8]
    y = cohort["y_pure"]
    pack = ArmPack(
        cohort["acoustic"],
        cohort["formants"],
        cohort["roi"],
        cohort["intra"],
        cohort["lengths"],
        cohort["empty"],
        y,
        holders,
        "joint",
    )
    batch = collate_mask([pack[i] for i in range(len(pack))])
    visual_mask = batch[-1]
    model.train()
    logits = model(*batch[:4], visual_mask, True)
    logits.sum().backward()
    if model.pool.onset_bias.grad is None:
        raise SystemExit("onset bias received no gradient")
    audio_pack = ArmPack(
        cohort["acoustic"],
        cohort["formants"],
        cohort["roi"],
        cohort["intra"],
        cohort["lengths"],
        cohort["empty"],
        y,
        holders,
        "audio",
    )
    audio_batch = collate_mask([audio_pack[i] for i in range(len(audio_pack))])
    with torch.no_grad():
        audio_logits = model(*audio_batch[:4], audio_batch[-1], False)
    print(
        json.dumps(
            {
                "empty_audit": audit,
                "n_params": params,
                "base_params": base_params,
                "added_params": params - base_params,
                "joint_logits": list(logits.shape),
                "audio_logits": list(audio_logits.shape),
                "onset_bias_grad": float(model.pool.onset_bias.grad),
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("audio", "mouth", "joint", "both", "all"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()
    cohort = load_cohort()
    audit = empty_audit(cohort)
    if args.check_model:
        check_model(cohort)
        return
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_empty.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    protocol = OUT / "protokol_terkunci.json"
    if not protocol.is_file():
        raise SystemExit("locked protocol is missing")
    modes = MODES if args.arm in ("all", "both") else (args.arm,)
    if args.compare_only:
        compare(audit)
        return
    for mode in modes:
        train_arm(mode, cohort["y_pure"], cohort, args.max_folds)
    if args.max_folds:
        return
    if set(modes) == set(MODES):
        compare(audit)


if __name__ == "__main__":
    main()
