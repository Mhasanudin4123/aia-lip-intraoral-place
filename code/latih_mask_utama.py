"""Primary empty-frame mask for the matched place encoder.

Locked before any fold of this run is scored. Equation (2) is unchanged:
the joint-minus-audio accuracy interval must lie entirely above zero, and
mean fold macro-F1 must rise by at least 0.05.

The supplementary mask (hasil/latih_mask_empty.py) still ran each all-zero
64x64 crop through the visual stem, then zeroed the fused state. Batch
normalization therefore saw those crops. This run does not. On the mouth
and joint arms an all-zero crop never enters either convolution or either
batch-normalization layer. Its visual code is exact zero. The same frame is
then removed from the depthwise kernel, from Transformer attention, and from
the masked mean. The audio arm is not retrained: it never receives the crop,
and retraining it would move the control. Cepstral normalization is the
normalization already used for Table 8 and Table 13.

Bootstrap seeds were chosen with the rule, before scoring:
  20261232  Task A, clean 50-fold cohort (Table 8 protocol)
  20261233  Task B, clean 50-fold cohort (Table 13 protocol)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_mask_empty import EXPECTED_EMPTY_CLIPS, EXPECTED_EMPTY_FRAMES, load_cohort
from loso51_two_stage_place50_arm import PLACE_OF_CLASS, Place50Encoder

ROOT = base.ROOT
OUT = ROOT / "hasil" / "mask_utama"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
TASKA_BOOT = 20261232
TASKB_BOOT = 20261233
AUDIO_LEDGER = {
    "taskA": ROOT / "hasil" / "taskA_50" / "encoder_audio.json",
    "taskB": ROOT / "hasil" / "ablasi_tanpa_terapis" / "audio.json",
}


class StemMaskedPlace50Encoder(Place50Encoder):
    """76,719 parameters. All-zero crops are not visual inputs."""

    def forward(self, acoustic, formants, roi, intra, visual_mask):
        if visual_mask.dtype != torch.bool:
            raise RuntimeError("visual mask must be boolean")
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        b, t, h, w = roi.shape
        flat = visual_mask.reshape(-1)
        v = a.new_zeros(b, t, a.shape[-1])
        if bool(flat.any()):
            roi_v = roi.reshape(b * t, h, w)[flat].unsqueeze(1)
            intra_v = intra.reshape(b * t, intra.shape[-1])[flat].unsqueeze(1)
            coded = self.visual(roi_v, intra_v).squeeze(1).to(dtype=a.dtype)
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            v = v.reshape(b * t, a.shape[-1]).index_copy(0, idx, coded).view(b, t, a.shape[-1])
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = visual_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~visual_mask)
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
        if mode not in ("mouth", "joint"):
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


def run_epoch(model, loader, opt, weights, device, train, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    use_amp = device.type == "cuda"
    for a, f, r, io, y, mask in loader:
        a, f, r, io, y, mask = [t.to(device, non_blocking=True) for t in (a, f, r, io, y, mask)]
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(a, f, r, io, mask)
            loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
        total += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
    return total / max(n, 1), np.concatenate(y_all), np.concatenate(logits_all)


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
    return {
        "valid_frames": int(lengths.sum()),
        "empty_frames": int(empty.sum()),
        "clips_with_an_empty_frame": int(empty.any(1).sum()),
        "therapist_clips": int(ther.sum()),
        "therapist_empty_frames": int(empty[ther].sum()),
        "retained_clips": int(retained.sum()),
        "retained_empty_frames": int(empty[retained].sum()),
        "retained_clips_with_an_empty_frame": int(empty[retained].any(1).sum()),
        "retained_valid_frames": int(lengths[retained].sum()),
    }


def ledger_path(cohort_name: str, mode: str) -> Path:
    return OUT / f"{cohort_name}_{mode}.json"


def read_folds(path: Path, cohort_name: str, mode: str) -> list:
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("cohort") != cohort_name or payload.get("mode") != mode:
        raise SystemExit(f"{path.name} cohort or mode mismatch")
    if payload.get("empty_frame_rule") != "stem_and_temporal":
        raise SystemExit(f"{path.name} used a different mask")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} was written with a different PyTorch")
    return payload.get("folds", [])


def write_folds(path: Path, cohort_name: str, mode: str, folds: list, n_params: int) -> None:
    path.write_text(
        json.dumps(
            {
                "cohort": cohort_name,
                "mode": mode,
                "empty_frame_rule": "stem_and_temporal",
                "mask_definition": (
                    "an all-zero 64x64 crop does not enter either visual convolution or either "
                    "batch-normalization layer; the frame is then removed from the depthwise "
                    "kernel, Transformer attention, and the masked mean"
                ),
                "audio_arm_retrained": False,
                "architecture": "StemMaskedPlace50Encoder",
                "n_params": int(n_params),
                "torch": REQUIRED_TORCH,
                "folds_completed": len(folds),
                "folds": folds,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_visual(cohort_name: str, mode: str, y_place: np.ndarray, cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    n_params = sum(p.numel() for p in StemMaskedPlace50Encoder().parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"encoder drifted: {n_params}")
    speakers = cohort["speakers"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    path = ledger_path(cohort_name, mode)
    folds = read_folds(path, cohort_name, mode)
    print(f"resume {cohort_name}/{mode} from {len(folds)} folds", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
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
        model = StemMaskedPlace50Encoder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: MaskPack(
            ac_n, fo_n, cohort["roi"], io_n, lengths, cohort["empty"], y_place, idx, mode
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_mask, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_mask, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_mask, pin_memory=True),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            run_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = run_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{cohort_name}/{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{cohort_name}/{mode} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"{cohort_name}/{mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"empty={int(cohort['empty'][test_idx].sum())} {elapsed:.1f}s",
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
                "empty_frames_in_test": int(cohort["empty"][test_idx].sum()),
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
        write_folds(path, cohort_name, mode, folds, n_params)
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
    return taska.arm_block(name, packed, np.concatenate(true_all), np.concatenate(pred_all))


def audio_rows(cohort_name: str) -> list:
    payload = json.loads(AUDIO_LEDGER[cohort_name].read_text(encoding="utf-8"))
    if payload.get("folds_completed") != 50:
        raise SystemExit(f"{cohort_name} audio ledger is not a finished 50-fold run")
    if payload.get("therapist_excluded_from_all_splits") is not True:
        raise SystemExit(f"{cohort_name} audio ledger still admits the therapist folder")
    if payload.get("n_params") != base.LOCKED_PARAMS:
        raise SystemExit(f"{cohort_name} audio parameter count drifted")
    rows = []
    for fold in payload["folds"]:
        if cohort_name == "taskA":
            y_true = np.asarray(fold["y_true"], np.int64)
            y_pred = np.asarray(fold["y_pred"], np.int64)
        else:
            y_true = PLACE_OF_CLASS[np.asarray(fold["y_true"], np.int64)]
            y_pred = np.asarray(fold["proba"], np.float64).argmax(1)
        metrics = taska.fold_metrics(y_true, y_pred)
        if abs(metrics["place_accuracy"] - float(fold["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{cohort_name} audio fold {fold['fold']} does not match its ledger")
        rows.append(
            {
                "fold": fold["fold"],
                "seed": fold["seed"],
                "test_speaker": fold["test_speaker"],
                "place_accuracy": metrics["place_accuracy"],
                "y_true": y_true.tolist(),
                "y_pred": y_pred.tolist(),
            }
        )
    return rows


def paper_round(summary: dict) -> dict:
    rounded = taska.paper_numbers(
        {
            "arms": summary["arms"],
            "contrasts": summary["contrasts"],
            "equation_2_passed": summary["equation_2_passed"],
        }
    )
    return rounded


def compare(cohort_name: str, boot_seed: int, audit: dict) -> dict:
    rows = {"audio": audio_rows(cohort_name)}
    for mode in ("mouth", "joint"):
        payload = json.loads(ledger_path(cohort_name, mode).read_text(encoding="utf-8"))
        if payload.get("folds_completed") != 50:
            raise SystemExit(f"{cohort_name}/{mode} needs 50 folds")
        rows[mode] = payload["folds"]
    arms = {name: arm_from_rows(name, rows[name]) for name in ("audio", "mouth", "joint")}
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"{cohort_name}/{mode} speaker order drifted")
        if THERAPIST in arms[mode]["test_speaker"]:
            raise SystemExit(f"{cohort_name}/{mode} still tests the therapist folder")
    crop = taska.contrast(arms, "joint", "audio", boot_seed)
    mouth_gap = taska.contrast(arms, "mouth", "audio", boot_seed)
    passed = bool(
        crop["speaker_equal_accuracy"]["ci_entirely_above_zero"] and crop["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )
    summary = {
        "analysis": f"clean_50_fold_{cohort_name}_stem_empty_mask",
        "cohort": cohort_name,
        "empty_frame_rule": "stem_and_temporal",
        "empty_frames_excluded_from_visual_stem": True,
        "audio_arm_retrained": False,
        "audio_ledger": str(AUDIO_LEDGER[cohort_name]),
        "boot_seed": boot_seed,
        "equation_2_passed": passed,
        "pass_rule": {
            "contrast": "joint_minus_audio",
            "accuracy_cluster_ci_entirely_above_zero": True,
            "macro_f1_mean_delta_at_least": base.F1_GAIN_MIN,
            "boot_seed": boot_seed,
            "n_boot": base.N_BOOT,
            "applied_to_folds": 50,
            "rule_changed_after_seeing_results": False,
        },
        "empty_audit": audit,
        "arms": {name: taska.public(arms[name]) for name in ("audio", "mouth", "joint")},
        "contrasts": {"joint_minus_audio": crop, "mouth_minus_audio": mouth_gap},
    }
    summary["paper_rounding"] = paper_round(summary)
    (OUT / f"{cohort_name}_ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"cohort": cohort_name, "equation_2_passed": passed, "paper_rounding": summary["paper_rounding"]}, indent=2), flush=True)
    return summary


def check_mask(cohort: dict) -> None:
    audit = empty_audit(cohort)
    model = StemMaskedPlace50Encoder()
    n_params = sum(p.numel() for p in model.parameters())
    if n_params != base.LOCKED_PARAMS:
        raise SystemExit(f"check failed: {n_params} parameters")
    holders = np.flatnonzero(cohort["empty"].any(1))[:8]
    if len(holders) < 4:
        raise SystemExit("not enough clips with an empty frame")
    y = cohort["y_pure"]
    pack = MaskPack(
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
    expected = int(visual_mask.sum())
    seen = {"calls": 0, "frames": 0, "zeros": 0}

    def hook(_module, inputs, _output):
        x = inputs[0]
        seen["calls"] += 1
        seen["frames"] += int(x.shape[0])
        seen["zeros"] += int((x.flatten(1).abs().sum(1) == 0).sum())

    handle = model.visual.cnn[0].register_forward_hook(hook)
    model.train()
    logits = model(*batch[:4], visual_mask)
    logits.sum().backward()
    handle.remove()
    grad = model.visual.cnn[0].weight.grad
    legacy = {"zeros": 0}

    def legacy_hook(_module, inputs, _output):
        x = inputs[0]
        legacy["zeros"] += int((x.flatten(1).abs().sum(1) == 0).sum())

    old = Place50Encoder()
    old_handle = old.visual.cnn[0].register_forward_hook(legacy_hook)
    length = torch.zeros_like(visual_mask)
    for i, clip in enumerate(holders):
        length[i, : int(cohort["lengths"][clip])] = True
    with torch.no_grad():
        old(batch[0], batch[1], batch[2], batch[3], length)
    old_handle.remove()
    if seen["calls"] != 1 or seen["frames"] != expected or seen["zeros"] != 0:
        raise SystemExit(f"stem mask failed: {seen} expected {expected}")
    if grad is None or float(grad.abs().sum()) == 0:
        raise SystemExit("valid frames did not train the first convolution")
    if legacy["zeros"] <= 0:
        raise SystemExit("the unmasked encoder did not receive an all-zero crop in this batch")
    print(
        json.dumps(
            {
                "empty_audit": audit,
                "stem_frames": seen["frames"],
                "stem_all_zero_frames": seen["zeros"],
                "unmasked_stem_all_zero_frames_in_same_batch": legacy["zeros"],
                "n_params": n_params,
            },
            indent=2,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("taskA", "taskB", "both"), default="both")
    parser.add_argument("--arm", choices=("mouth", "joint", "both"), default="both")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--check-mask", action="store_true")
    args = parser.parse_args()
    cohort = load_cohort()
    audit = empty_audit(cohort)
    if args.check_mask:
        check_mask(cohort)
        return
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_empty.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    jobs = ("taskA", "taskB") if args.cohort == "both" else (args.cohort,)
    modes = ("mouth", "joint") if args.arm == "both" else (args.arm,)
    labels = {"taskA": cohort["y_pure"], "taskB": cohort["y_route"]}
    seeds = {"taskA": TASKA_BOOT, "taskB": TASKB_BOOT}
    if args.compare_only:
        for name in jobs:
            compare(name, seeds[name], audit)
        return
    for name in jobs:
        for mode in modes:
            train_visual(name, mode, labels[name], cohort, args.max_folds)
        if not args.max_folds and set(modes) == {"mouth", "joint"}:
            compare(name, seeds[name], audit)


if __name__ == "__main__":
    main()
