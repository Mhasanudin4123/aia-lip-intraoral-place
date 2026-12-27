"""Retrain the remaining 51-fold readings on the clean 50-fold cohort.

Locked in hasil/unifikasi_50/protokol_terkunci.json before any fold of this
run is scored. Table 7 remains the primary concatenation test.

Task A labels train FiLM, the gated mix, the three 96x96 heads, and the
frozen Auto-AVSR head. Task B routing labels train the acoustic five-class
head and the manner heads, then Equation (5) composes five-way accuracy
and the true-place ceiling. The therapist folder stays out of every split.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
import latih_fusi_film_gated as fusion
from latih_joint_audio_tetap import JointPack, collate_joint
from latih_mask_empty import load_cohort
from latih_mask_utama import empty_audit
from latih_tempat_murni import pure_labels
from loso51_autoavsr_frontend_place import FEAT_NPZ, SmallPlaceHead, cmvn_seq as frontend_cmvn
from loso51_manner_retrain_multilayer_arm import cmvn_clip_list
from loso51_place96_only_arm import (
    BATCH as CROP_BATCH,
    LR as CROP_LR,
    Place96STTE,
    class_weights as crop_weights,
    n_parameters as crop_params,
    place_loss,
    unpack,
)
from loso51_place96_repr_arm import (
    MULTI,
    PLACE as PLACE96,
    PlaceRepr,
    clip_moments,
    cmvn_table,
    n_parameters as pool_params,
)
from loso51_two_stage_arm import WITHIN, class_weights as manner_weights, fit_proba, load_inputs
from loso51_two_stage_place50_arm import CLASS_TO_ID, CLASSES, PLACE_OF_CLASS
from expr09_acoustic_five import AcousticFiveHead, Pack as FivePack, collate as five_collate

ROOT = base.ROOT
OUT = ROOT / "hasil" / "unifikasi_50"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
AUDIO_LEDGER = ROOT / "hasil" / "taskA_50" / "encoder_audio.json"
JOINT_LEDGER = ROOT / "hasil" / "mask_utama_audio_tetap" / "taskA_joint.json"
TASKB_JOINT = ROOT / "hasil" / "mask_utama_audio_tetap" / "taskB_joint.json"
SEEDS = {
    "film": 20261242,
    "gated": 20261243,
    "crop96_iter1": 20261244,
    "crop96_iter2": 20261245,
    "crop96_pool": 20261246,
    "frontend": 20261247,
    "compose": 20261248,
    "ceiling": 20261249,
}
JOBS = (
    "film",
    "gated",
    "frontend",
    "acoustic",
    "manner",
    "compose",
    "crop96_iter1",
    "crop96_iter2",
    "crop96_pool",
)


def require_protocol() -> dict:
    if not PROTOCOL.is_file():
        raise SystemExit("locked protocol is missing")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol is not locked")
    if protocol.get("bootstrap_seeds") != {
        "film_minus_audio": 20261242,
        "gated_minus_audio": 20261243,
        "crop96_iter1": 20261244,
        "crop96_iter2": 20261245,
        "crop96_pool": 20261246,
        "frontend": 20261247,
        "five_way_compose": 20261248,
        "true_place_ceiling": 20261249,
    }:
        raise SystemExit("bootstrap seeds drifted")
    return protocol


def kept_speakers(speakers: np.ndarray) -> tuple[list[str], list[str], dict]:
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    return unique, kept, seed_of


def fold_split(speakers, test_spk, seed, unique, max_folds):
    test_idx = np.flatnonzero(speakers == test_spk)
    pool = np.flatnonzero((speakers != test_spk) & (speakers != THERAPIST))
    tr_idx, va_idx = base.split_inner(pool, speakers, 0.2, seed)
    if max_folds:
        if np.any(speakers[np.concatenate([tr_idx, va_idx, test_idx])] == THERAPIST):
            raise SystemExit("therapist clip entered a partial fold")
    else:
        taska.assert_clean(speakers, tr_idx, va_idx, test_idx, [s for s in unique if s != THERAPIST])
    return tr_idx, va_idx, test_idx


def ledger(name: str) -> Path:
    return OUT / f"{name}.json"


def read_folds(name: str, expect: dict) -> list:
    path = ledger(name)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    for key, value in expect.items():
        if payload.get(key) != value:
            raise SystemExit(f"{path.name} {key} mismatch")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} torch build drifted")
    return payload.get("folds", [])


def write_folds(name: str, meta: dict, folds: list) -> None:
    body = dict(meta)
    body["torch"] = REQUIRED_TORCH
    body["folds_completed"] = len(folds)
    body["folds"] = folds
    ledger(name).write_text(json.dumps(body, indent=2), encoding="utf-8")


def masked_visual(stem, roi, intra, stem_mask):
    b, t, h, w = roi.shape
    width = 64
    v = roi.new_zeros(b, t, width)
    flat = stem_mask.reshape(-1)
    if bool(flat.any()):
        roi_v = roi.reshape(b * t, h, w)[flat].unsqueeze(1)
        intra_v = intra.reshape(b * t, intra.shape[-1])[flat].unsqueeze(1)
        coded = stem(roi_v, intra_v).squeeze(1).to(dtype=v.dtype)
        idx = flat.nonzero(as_tuple=False).squeeze(1)
        v = v.reshape(b * t, width).index_copy(0, idx, coded).view(b, t, width)
    return v


class MaskedFiLM(fusion.Place50FiLM):
    def forward(self, acoustic, formants, roi, intra, time_mask, stem_mask):
        a = self._acoustic(acoustic, formants)
        v = masked_visual(self.visual, roi, intra, stem_mask)
        h = self.fuse_norm((1.0 + self.fuse(v)) * a + self.film_beta(v))
        return pool_time(self, h, time_mask)


class MaskedGated(fusion.Place50Gated):
    def forward(self, acoustic, formants, roi, intra, time_mask, stem_mask):
        a = self._acoustic(acoustic, formants)
        v = masked_visual(self.visual, roi, intra, stem_mask)
        gate = torch.sigmoid(self.fuse(torch.cat([a, v], -1)))
        h = self.fuse_norm(gate * a + (1.0 - gate) * v)
        return pool_time(self, h, time_mask)


def pool_time(model, h, time_mask):
    gate = time_mask.to(dtype=h.dtype).unsqueeze(-1)
    h = h * gate
    h = h + model.dw(h.transpose(1, 2)).transpose(1, 2)
    h = h * gate
    h = model.encoder(h, src_key_padding_mask=~time_mask)
    h = model.norm(h)
    pooled = (h * gate).sum(1) / gate.sum(1).clamp_min(1.0)
    return model.head(pooled)


def run_joint_epoch(model, loader, opt, weights, device, train, scaler):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    for a, f, r, io, y, time_mask, stem_mask in loader:
        tensors = [a, f, r, io, y, time_mask, stem_mask]
        a, f, r, io, y, time_mask, stem_mask = [t.to(device, non_blocking=True) for t in tensors]
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(a, f, r, io, time_mask, stem_mask)
            loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
    return total / max(n, 1), np.concatenate(y_all), np.concatenate(logits_all)


def train_fusion(name: str, cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    builder = {"film": MaskedFiLM, "gated": MaskedGated}[name]
    n_params = fusion.assert_budget(name)
    speakers = cohort["speakers"]
    unique, kept, seed_of = kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds(name, {"operator": name, "label_set": "task_a_purified"})
    print(f"resume {name} from {len(folds)} folds params={n_params}", flush=True)
    y_place = cohort["y_pure"]
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        tr_idx, va_idx, test_idx = fold_split(speakers, test_spk, seed, unique, max_folds)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n, fo_n, io_n = base.normalize(
            "joint", cohort["acoustic"], cohort["formants"], cohort["intra"],
            cohort["lengths"], speakers, tr_idx, test_idx, apply_idx,
        )
        model = builder().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx: JointPack(
            ac_n, fo_n, cohort["roi"], io_n, cohort["lengths"], cohort["empty"], y_place, idx
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_joint, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_joint, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_joint, pin_memory=True),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            run_joint_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = run_joint_epoch(model, loaders["va"], opt, weights, device, False, scaler)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{name} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_joint_epoch(model, loaders["te"], opt, weights, device, False, scaler)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{name} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        print(
            f"{name} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )
        folds.append(fold_record(fi, seed, test_spk, tr_idx, va_idx, metrics, yt, pred, proba, n_params, cohort, test_idx))
        write_folds(
            name,
            {
                "operator": name,
                "label_set": "task_a_purified",
                "cohort": "clean_50",
                "empty_frame_rule": "stem_only_audio_retained",
                "n_params": n_params,
                "audio_arm_retrained": False,
            },
            folds,
        )
        del model
        torch.cuda.empty_cache()


def fold_record(fi, seed, test_spk, tr_idx, va_idx, metrics, yt, pred, proba, n_params, cohort, test_idx):
    return {
        "fold": fi + 1,
        "seed": int(seed),
        "test_speaker": test_spk,
        "n_test": metrics["n_test"],
        "n_train": int(len(tr_idx)),
        "n_inner_validation": int(len(va_idx)),
        "therapist_clips_in_train": 0,
        "therapist_clips_in_inner_validation": 0,
        "therapist_clips_in_test": 0,
        "n_params": int(n_params),
        "empty_frames_in_test": int(cohort["empty"][test_idx].sum()) if "empty" in cohort else None,
        "place_accuracy": metrics["place_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "alveolar_to_labial": metrics["alveolar_to_labial"],
        "n_alveolar": metrics["n_alveolar"],
        "y_true": np.asarray(yt, int).tolist(),
        "y_pred": np.asarray(pred, int).tolist(),
        "proba": np.round(proba, 6).tolist(),
    }


class FeatPack(Dataset):
    def __init__(self, feats, lengths, empty, y, indices):
        self.feats = feats
        self.lengths = lengths
        self.empty = empty
        self.y = y
        self.indices = np.asarray(indices, np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        keep = torch.from_numpy(~self.empty[idx, :t])
        if int(keep.sum()) < 1:
            raise RuntimeError(f"clip {idx} has no non-empty crop")
        x = torch.from_numpy(self.feats[idx, :t].astype(np.float32))
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return x, y, keep


def collate_feat(batch):
    xs, ys, keeps = zip(*batch)
    lens = [int(k.shape[0]) for k in keeps]
    t_max, b = max(lens), len(batch)
    x = torch.zeros(b, t_max, 512)
    mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, t in enumerate(lens):
        x[i, :t] = xs[i]
        mask[i, :t] = keeps[i]
    return x, torch.stack(ys), mask


def run_head_epoch(model, loader, opt, weights, device, train):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    for x, y, mask in loader:
        x, y, mask = x.to(device), y.to(device), mask.to(device)
        logits = model(x, mask)
        loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        total += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
    return total / max(n, 1), np.concatenate(y_all), np.concatenate(logits_all)


def train_frontend(cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    cached = np.load(FEAT_NPZ)
    feats = cached["feats"]
    if feats.shape[0] != 895:
        raise SystemExit("frontend feature cache does not hold 895 clips")
    n_params = sum(p.numel() for p in SmallPlaceHead().parameters())
    if n_params != 37763:
        raise SystemExit(f"frontend head has {n_params} parameters")
    speakers = cohort["speakers"]
    unique, kept, seed_of = kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds("frontend", {"label_set": "task_a_purified", "head_params": 37763})
    print(f"resume frontend from {len(folds)} folds", flush=True)
    y_place = cohort["y_pure"]
    routing = np.asarray([str(c) in {"D_N", "T_D"} for c in cohort["labels"]])
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        tr_idx, va_idx, test_idx = fold_split(speakers, test_spk, seed, unique, max_folds)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        normed = frontend_cmvn(feats.astype(np.float32), cohort["lengths"], speakers, tr_idx, apply_idx)
        normed = frontend_cmvn(normed, cohort["lengths"], speakers, test_idx, test_idx)
        model = SmallPlaceHead().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        weights = base.class_weights(y_place[tr_idx], 3)
        loaders = {
            "tr": DataLoader(FeatPack(normed, cohort["lengths"], cohort["empty"], y_place, tr_idx), base.BATCH, True, collate_fn=collate_feat),
            "va": DataLoader(FeatPack(normed, cohort["lengths"], cohort["empty"], y_place, va_idx), base.BATCH, False, collate_fn=collate_feat),
            "te": DataLoader(FeatPack(normed, cohort["lengths"], cohort["empty"], y_place, test_idx), base.BATCH, False, collate_fn=collate_feat),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            run_head_epoch(model, loaders["tr"], opt, weights, device, True)
            va_loss, _, _ = run_head_epoch(model, loaders["va"], opt, weights, device, False)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"frontend fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_head_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"frontend fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        route = routing[test_idx]
        print(
            f"frontend fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        row = fold_record(fi, seed, test_spk, tr_idx, va_idx, metrics, yt, pred, proba, n_params, cohort, test_idx)
        row["routing_alveolar_to_labial"] = int(np.sum(route & (pred == 0)))
        row["n_routing_alveolar"] = int(route.sum())
        folds.append(row)
        write_folds(
            "frontend",
            {
                "label_set": "task_a_purified",
                "cohort": "clean_50",
                "head_params": 37763,
                "empty_frame_rule": "mouth_only_drop_empty",
                "feature_cache": str(FEAT_NPZ),
            },
            folds,
        )
        del model
        torch.cuda.empty_cache()


def train_acoustic(cohort: dict, max_folds: int) -> None:
    device = torch.device("cuda")
    n_params = sum(p.numel() for p in AcousticFiveHead().parameters())
    if n_params != 66933:
        raise SystemExit(f"acoustic five head has {n_params} parameters")
    speakers = cohort["speakers"]
    unique, kept, seed_of = kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    y5 = np.asarray([CLASS_TO_ID[str(c)] for c in cohort["labels"]], dtype=np.int64)
    folds = read_folds("acoustic_five", {"label_set": "five_way_pair", "n_params": 66933})
    print(f"resume acoustic_five from {len(folds)} folds", flush=True)
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        tr_idx, va_idx, test_idx = fold_split(speakers, test_spk, seed, unique, max_folds)
        apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
        ac_n = base.cmvn_seq(cohort["acoustic"].astype(np.float32), cohort["lengths"], speakers, tr_idx, apply_idx)
        ac_n = base.cmvn_seq(ac_n, cohort["lengths"], speakers, test_idx, test_idx)
        fo_n = base.cmvn_seq(cohort["formants"], cohort["lengths"], speakers, tr_idx, apply_idx)
        fo_n = base.cmvn_seq(fo_n, cohort["lengths"], speakers, test_idx, test_idx)
        model = AcousticFiveHead().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y5[tr_idx], 5)
        loaders = {
            "tr": DataLoader(FivePack(ac_n, fo_n, cohort["lengths"], y5, tr_idx), base.BATCH, True, collate_fn=five_collate),
            "va": DataLoader(FivePack(ac_n, fo_n, cohort["lengths"], y5, va_idx), base.BATCH, False, collate_fn=five_collate),
            "te": DataLoader(FivePack(ac_n, fo_n, cohort["lengths"], y5, test_idx), base.BATCH, False, collate_fn=five_collate),
        }
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            five_epoch(model, loaders["tr"], opt, weights, device, True, scaler)
            va_loss, _, _ = five_epoch(model, loaders["va"], opt, weights, device, False, scaler)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"acoustic fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = five_epoch(model, loaders["te"], opt, weights, device, False, scaler)
        if not np.array_equal(yt, y5[test_idx]):
            raise SystemExit(f"acoustic fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        acc = float(np.mean(pred == yt))
        print(
            f"acoustic fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} acc={acc:.4f} "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )
        folds.append(
            {
                "fold": fi + 1,
                "seed": int(seed),
                "test_speaker": test_spk,
                "n_test": int(len(test_idx)),
                "n_train": int(len(tr_idx)),
                "n_inner_validation": int(len(va_idx)),
                "therapist_clips_in_train": 0,
                "selected_epoch": int(best_ep),
                "accuracy": acc,
                "y_true": yt.astype(int).tolist(),
                "y_pred": pred.astype(int).tolist(),
                "proba": np.round(proba, 6).tolist(),
            }
        )
        write_folds(
            "acoustic_five",
            {"label_set": "five_way_pair", "cohort": "clean_50", "n_params": 66933, "mouth_crop": False},
            folds,
        )
        del model
        torch.cuda.empty_cache()


def five_epoch(model, loader, opt, weights, device, train, scaler):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    for acoustic, formants, y, mask in loader:
        acoustic, formants, y, mask = [t.to(device) for t in (acoustic, formants, y, mask)]
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(acoustic, formants, mask)
            loss = F.cross_entropy(logits, y, weight=weights.to(device))
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += float(loss.item()) * len(y)
        n += len(y)
        logits_all.append(logits.detach().float().cpu().numpy())
        y_all.append(y.detach().cpu().numpy())
    return total / max(n, 1), np.concatenate(y_all), np.concatenate(logits_all)


def train_manner(max_folds: int) -> None:
    import loso51_frame_whisper_arm as fa

    for stage in ("labial", "alveolar"):
        x, lengths, speakers, y = load_inputs(stage)
        speakers = np.asarray(speakers).astype(str)
        unique, kept, seed_of = kept_speakers(speakers)
        if int(np.sum(speakers != THERAPIST)) != 814:
            raise SystemExit("manner archive does not hold 814 retained clips")
        if max_folds:
            kept = kept[:max_folds]
        name = f"manner_{stage}"
        folds = read_folds(name, {"stage": stage, "cohort": "clean_50"})
        print(f"resume {name} from {len(folds)} folds", flush=True)
        first, second = WITHIN[stage]
        for fi, test_spk in enumerate(kept):
            if fi < len(folds):
                continue
            started = time.perf_counter()
            seed = seed_of[test_spk]
            tr_idx, va_idx, test_idx = fold_split(speakers, test_spk, seed, unique, max_folds)
            apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
            x_fold = fa.per_speaker_acoustic_cmvn(
                x, lengths, speakers, fit_idx=tr_idx, apply_idx=apply_idx, acoustic_dim=x.shape[-1]
            )
            x_fold = fa.per_speaker_acoustic_cmvn(
                x_fold, lengths, speakers, fit_idx=test_idx, apply_idx=test_idx, acoustic_dim=x.shape[-1]
            )
            keep = np.isin(y, [first, second])
            tr_m = tr_idx[keep[tr_idx]]
            va_m = va_idx[keep[va_idx]]
            target = np.where(y == second, 1, 0).astype(np.int64)
            scaler = fa.fit_scaler(x_fold, lengths, tr_m)
            x_tr, m_tr = fa.apply_scaler(scaler, x_fold, lengths, tr_m)
            x_va, m_va = fa.apply_scaler(scaler, x_fold, lengths, va_m)
            x_te, m_te = fa.apply_scaler(scaler, x_fold, lengths, test_idx)
            weights = manner_weights(target[tr_m], 2)
            model = fa.FrameEncoder(
                np.random.default_rng(seed), x.shape[-1], n_classes=2, expected_params=None
            )
            proba, selected = fit_proba(
                model, x_tr, m_tr, target[tr_m], x_va, m_va, target[va_m], x_te, m_te, weights, seed
            )
            print(
                f"{name} fold {fi + 1}/{len(kept)} seed={seed} ep={selected} "
                f"{time.perf_counter() - started:.1f}s",
                flush=True,
            )
            folds.append(
                {
                    "fold": fi + 1,
                    "seed": int(seed),
                    "test_speaker": test_spk,
                    "n_test": int(len(test_idx)),
                    "n_inner": int(len(tr_m)),
                    "n_val": int(len(va_m)),
                    "therapist_clips_in_train": 0,
                    "selected_epoch": int(selected),
                    "y_true": y[test_idx].tolist(),
                    "proba": np.round(proba, 6).tolist(),
                    "n_params": int(model.n_params),
                }
            )
            write_folds(name, {"stage": stage, "cohort": "clean_50", "label_set": "five_way_pair"}, folds)


class Crop96Pack(Dataset):
    def __init__(self, streams, roi, empty, lengths, y, indices):
        self.streams = streams
        self.roi = roi
        self.empty = empty
        self.lengths = lengths
        self.y = y
        self.indices = np.asarray(indices, np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.lengths[idx])
        parts = [np.asarray(stream[idx][:t]) for stream in self.streams]
        roi = np.asarray(self.roi[idx][:t])
        keep = ~self.empty[idx, :t]
        return (*parts, roi, keep, int(self.y[idx]), t)


def collate_crop96(batch):
    t_max = max(item[-1] for item in batch)
    b = len(batch)
    wavlm = torch.zeros(b, t_max, 768)
    whisper = torch.zeros(b, t_max, 384)
    cues = torch.zeros(b, t_max, 9)
    intra = torch.zeros(b, t_max, 4)
    land = torch.zeros(b, t_max, 55)
    roi = torch.zeros(b, t_max, 96, 96)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    stem_mask = torch.zeros(b, t_max, dtype=torch.bool)
    ys = []
    for i, item in enumerate(batch):
        t = item[-1]
        wavlm[i, :t] = torch.from_numpy(np.asarray(item[0], np.float32))
        whisper[i, :t] = torch.from_numpy(np.asarray(item[1], np.float32))
        cues[i, :t] = torch.from_numpy(np.asarray(item[2], np.float32))
        intra[i, :t] = torch.from_numpy(np.asarray(item[3], np.float32))
        land[i, :t] = torch.from_numpy(np.asarray(item[4], np.float32))
        roi[i, :t] = torch.from_numpy(item[5].astype(np.float32) / 255.0)
        time_mask[i, :t] = True
        stem_mask[i, :t] = torch.from_numpy(np.asarray(item[6], dtype=bool))
        ys.append(item[7])
    return wavlm, whisper, cues, roi, intra, land, torch.tensor(ys), time_mask, stem_mask


class MaskedPlace96(Place96STTE):
    def forward(self, wavlm, whisper, cues, roi, intra, land, time_mask, stem_mask):
        b, t, h, w = roi.shape
        visual = roi.new_zeros(b, t, 8)
        flat = stem_mask.reshape(-1)
        if bool(flat.any()):
            coded = self.visual(roi.reshape(b * t, 1, h, w)[flat].float()).flatten(1)
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            visual = visual.reshape(b * t, 8).index_copy(0, idx, coded.to(dtype=visual.dtype)).view(b, t, 8)
        fused = torch.cat(
            [
                self.wavlm_proj(wavlm.float()),
                self.whisper_proj(whisper.float()),
                self.cue_proj(cues.float()),
                self.land_proj(land.float()),
                self.intra_proj(intra.float()),
                visual,
            ],
            dim=-1,
        )
        hdn = self.stem_norm(self.fuse(fused))
        return pool_time(self, hdn, time_mask)


class MaskedPlaceRepr(PlaceRepr):
    def lips_masked(self, roi, time_mask, stem_mask):
        b, t, h, w = roi.shape
        grid = roi.new_zeros(b, t, 8, 12, 12)
        flat = stem_mask.reshape(-1)
        if bool(flat.any()):
            coded = self.lips.space(roi.reshape(b * t, 1, h, w)[flat].float())
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            grid = grid.reshape(b * t, 8, 12, 12).index_copy(0, idx, coded.to(dtype=grid.dtype)).view(b, t, 8, 12, 12)
        grid = self.lips.time(grid.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4)
        grid = grid * stem_mask.to(dtype=grid.dtype)[:, :, None, None, None]
        kept = roi.new_zeros(b, t, 16)
        if bool(flat.any()):
            mixed = self.lips.keep(grid.reshape(b * t, 8, 12, 12)[flat])
            coded = self.lips.proj(mixed.flatten(1))
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            kept = kept.reshape(b * t, 16).index_copy(0, idx, coded.to(dtype=kept.dtype)).view(b, t, 16)
        return kept

    def forward(self, wavlm, whisper, cues, roi, intra, land, time_mask, stem_mask):
        acoustic, _ = self.wavlm_layers(wavlm)
        text, _ = self.whisper_layers(whisper)
        fused = torch.cat(
            [
                self.wavlm_proj(acoustic),
                self.whisper_proj(text),
                self.cue_proj(cues.float()),
                self.land_proj(land.float()),
                self.intra_proj(intra.float()),
                self.lips_masked(roi, time_mask, stem_mask),
            ],
            dim=-1,
        )
        hidden = self.stem_norm(self.fuse(fused))
        return pool_time(self, hidden, time_mask)


def load_crop96():
    z = np.load(PLACE96, allow_pickle=True)
    lengths = np.asarray(z["lengths"], dtype=np.int32)
    speakers = np.asarray(z["speakers"]).astype(str)
    roi = z["mouth_roi"]
    empty = np.zeros((len(lengths), int(lengths.max())), dtype=bool)
    for i, t in enumerate(lengths):
        empty[i, : int(t)] = roi[i, : int(t)].reshape(int(t), -1).max(1) == 0
    if int(empty.sum()) != 691:
        raise SystemExit(f"96x96 empty frames {int(empty.sum())} != 691")
    _sha, _letters, y_pure = pure_labels(base.ARCHIVE)
    return {
        "lengths": lengths,
        "speakers": speakers,
        "roi": roi,
        "empty": empty,
        "wavlm": unpack(z["wavlm_mean"], lengths, np.float32),
        "whisper": unpack(z["whisper_mean"], lengths, np.float32),
        "cues": unpack(z["place_cues"], lengths, np.float32),
        "intra": unpack(z["intra_oral"], lengths, np.float32),
        "land": unpack(z["landmarks"], lengths, np.float32),
        "y_pure": y_pure,
        "labels": np.asarray(z["labels"]).astype(str),
    }


def train_crop96(kind: str, max_folds: int) -> None:
    device = torch.device("cuda")
    data = load_crop96()
    speakers = data["speakers"]
    unique, kept, seed_of = kept_speakers(speakers)
    if max_folds:
        kept = kept[:max_folds]
    iteration = {"crop96_iter1": 1, "crop96_iter2": 2, "crop96_pool": 0}[kind]
    hard_negative = iteration == 2
    margin_weight = 1.0 if iteration == 2 else 0.5
    if kind == "crop96_pool":
        n_params = pool_params()
        if n_params != 129315:
            raise SystemExit(f"layer-pooling head has {n_params} parameters")
        print("loading multilayer archive into memory", flush=True)
        packed = np.load(MULTI)
        multi = {
            "wavlm_states": np.array(packed["wavlm_states"], copy=True),
            "whisper_states": np.array(packed["whisper_states"], copy=True),
        }
        packed.close()
        if multi["wavlm_states"].shape[0] != 895 or multi["whisper_states"].shape[0] != 895:
            raise SystemExit("multilayer archive does not hold 895 clips")
        wav_sum, wav_sq = clip_moments(multi["wavlm_states"], data["lengths"])
        whi_sum, whi_sq = clip_moments(multi["whisper_states"], data["lengths"])
    else:
        n_params = crop_params()
        if n_params != 125751:
            raise SystemExit(f"96x96 head has {n_params} parameters")
        multi = None
    folds = read_folds(kind, {"label_set": "task_a_purified", "n_params": n_params})
    print(f"resume {kind} from {len(folds)} folds params={n_params}", flush=True)
    y_place = data["y_pure"]
    for fi, test_spk in enumerate(kept):
        if fi < len(folds):
            continue
        started = time.perf_counter()
        seed = seed_of[test_spk]
        base.seed_all(seed)
        tr_idx, va_idx, test_idx = fold_split(speakers, test_spk, seed, unique, max_folds)
        both = np.concatenate([tr_idx, va_idx])
        if kind == "crop96_pool":
            streams_ready = None
            cue_f = cmvn_clip_list(data["cues"], speakers, tr_idx, both)
            cue_f = cmvn_clip_list(cue_f, speakers, test_idx, test_idx)
            intra_f = cmvn_clip_list(data["intra"], speakers, tr_idx, both)
            intra_f = cmvn_clip_list(intra_f, speakers, test_idx, test_idx)
            land_f = cmvn_clip_list(data["land"], speakers, tr_idx, both)
            land_f = cmvn_clip_list(land_f, speakers, test_idx, test_idx)
            wav_table = cmvn_table(wav_sum, wav_sq, data["lengths"], speakers, tr_idx, va_idx, test_idx)
            whi_table = cmvn_table(whi_sum, whi_sq, data["lengths"], speakers, tr_idx, va_idx, test_idx)
            model = MaskedPlaceRepr().to(device)
            loaders = {
                split: DataLoader(
                    PoolPack(multi, data, cue_f, intra_f, land_f, wav_table, whi_table, y_place, idx),
                    CROP_BATCH,
                    split == "tr",
                    collate_fn=collate_pool,
                )
                for split, idx in (("tr", tr_idx), ("va", va_idx), ("te", test_idx))
            }
        else:
            fitted = []
            for stream in (data["wavlm"], data["whisper"], data["cues"], data["intra"], data["land"]):
                step = cmvn_clip_list(stream, speakers, tr_idx, both)
                step = cmvn_clip_list(step, speakers, test_idx, test_idx)
                fitted.append(step)
            model = MaskedPlace96().to(device)
            pack = lambda idx, fitted=fitted: Crop96Pack(
                fitted, data["roi"], data["empty"], data["lengths"], y_place, idx
            )
            loaders = {
                "tr": DataLoader(pack(tr_idx), CROP_BATCH, True, collate_fn=collate_crop96),
                "va": DataLoader(pack(va_idx), CROP_BATCH, False, collate_fn=collate_crop96),
                "te": DataLoader(pack(test_idx), CROP_BATCH, False, collate_fn=collate_crop96),
            }
        opt = AdamW(model.parameters(), lr=CROP_LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = crop_weights(y_place[tr_idx]).to(device)
        best_loss, best_state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, base.EPOCHS + 1):
            crop_epoch(model, loaders["tr"], opt, weights, device, True, scaler, margin_weight, hard_negative)
            va_loss = crop_epoch(model, loaders["va"], opt, weights, device, False, scaler, margin_weight, False)
            if kind == "crop96_pool" and (ep == 1 or ep % 5 == 0):
                print(f"{kind} fold {fi + 1} epoch {ep} val={va_loss:.4f}", flush=True)
            if va_loss < best_loss - 1e-6:
                best_loss, best_ep, stale = va_loss, ep, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        if best_state is None:
            raise SystemExit(f"{kind} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        yt, proba = crop_predict(model, loaders["te"], device)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{kind} fold {fi + 1} prediction order mismatch")
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        print(
            f"{kind} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        folds.append(
            fold_record(fi, seed, test_spk, tr_idx, va_idx, metrics, yt, pred, proba, n_params, data, test_idx)
        )
        write_folds(
            kind,
            {
                "label_set": "task_a_purified",
                "cohort": "clean_50",
                "n_params": n_params,
                "iteration": iteration,
                "empty_frame_rule": "stem_skip_audio_retained",
            },
            folds,
        )
        del model
        torch.cuda.empty_cache()


class PoolPack(Dataset):
    def __init__(self, multi, data, cues, intra, land, wav_table, whi_table, y, indices):
        self.multi = multi
        self.data = data
        self.cues = cues
        self.intra = intra
        self.land = land
        self.wav_table = wav_table
        self.whi_table = whi_table
        self.y = y
        self.indices = np.asarray(indices, np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        t = int(self.data["lengths"][idx])
        speaker = str(self.data["speakers"][idx])
        w_mu, w_sd = self.wav_table[speaker]
        h_mu, h_sd = self.whi_table[speaker]
        wav = (np.asarray(self.multi["wavlm_states"][idx, :t], np.float32) - w_mu) / w_sd
        whi = (np.asarray(self.multi["whisper_states"][idx, :t], np.float32) - h_mu) / h_sd
        return (
            wav.astype(np.float16),
            whi.astype(np.float16),
            self.cues[idx],
            np.asarray(self.data["roi"][idx, :t]),
            self.intra[idx],
            self.land[idx],
            ~self.data["empty"][idx, :t],
            int(self.y[idx]),
            t,
        )


def collate_pool(batch):
    t_max = max(item[-1] for item in batch)
    b = len(batch)
    wavlm = torch.zeros(b, t_max, 12, 768, dtype=torch.float16)
    whisper = torch.zeros(b, t_max, 4, 384, dtype=torch.float16)
    cues = torch.zeros(b, t_max, 9)
    intra = torch.zeros(b, t_max, 4)
    land = torch.zeros(b, t_max, 55)
    roi = torch.zeros(b, t_max, 96, 96)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    stem_mask = torch.zeros(b, t_max, dtype=torch.bool)
    ys = []
    for i, item in enumerate(batch):
        t = item[-1]
        wavlm[i, :t] = torch.from_numpy(item[0])
        whisper[i, :t] = torch.from_numpy(item[1])
        cues[i, :t] = torch.from_numpy(np.asarray(item[2], np.float32))
        roi[i, :t] = torch.from_numpy(item[3].astype(np.float32) / 255.0)
        intra[i, :t] = torch.from_numpy(np.asarray(item[4], np.float32))
        land[i, :t] = torch.from_numpy(np.asarray(item[5], np.float32))
        time_mask[i, :t] = True
        stem_mask[i, :t] = torch.from_numpy(np.asarray(item[6], dtype=bool))
        ys.append(item[7])
    return wavlm, whisper, cues, roi, intra, land, torch.tensor(ys), time_mask, stem_mask


def crop_epoch(model, loader, opt, weights, device, train, scaler, margin_weight, hard_negative):
    model.train(train)
    total, seen = 0.0, 0
    for batch in loader:
        moved = [item.to(device, non_blocking=True) for item in batch]
        *features, yb, time_mask, stem_mask = moved
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(*features, time_mask, stem_mask)
            loss = place_loss(logits, yb, weights, margin_weight=margin_weight, hard_negative=hard_negative and train)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        total += float(loss.detach()) * len(yb)
        seen += len(yb)
    return total / max(seen, 1)


@torch.inference_mode()
def crop_predict(model, loader, device):
    model.eval()
    ys, chunks = [], []
    for batch in loader:
        moved = [item.to(device, non_blocking=True) for item in batch]
        *features, yb, time_mask, stem_mask = moved
        with torch.amp.autocast("cuda", enabled=True):
            logits = model(*features, time_mask, stem_mask).float()
        ys.append(yb.cpu().numpy())
        chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(ys), np.concatenate(chunks)


def cluster_ci(values, seed):
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(base.N_BOOT, len(values)))
    means = values[draws].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [float(lo), float(hi)]


def arm_from_ledger(path: Path, label_set: str) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("folds_completed") != 50:
        raise SystemExit(f"{path.name} needs 50 folds")
    rows = []
    true_all, pred_all = [], []
    for fold in payload["folds"]:
        yt = np.asarray(fold["y_true"], np.int64)
        yp = np.asarray(fold["y_pred"], np.int64)
        metrics = taska.fold_metrics(yt, yp)
        rows.append({**fold, **metrics})
        true_all.append(yt)
        pred_all.append(yp)
    block = taska.arm_block(path.stem, rows, np.concatenate(true_all), np.concatenate(pred_all))
    block["label_set"] = label_set
    return block


def score_all() -> dict:
    require_protocol()
    audio = arm_from_ledger(AUDIO_LEDGER, "task_a_purified")
    joint = arm_from_ledger(JOINT_LEDGER, "task_a_purified")
    summary = {"cohort": "clean_50", "primary_table7_unchanged": True, "readings": {}}
    for name, seed in (("film", SEEDS["film"]), ("gated", SEEDS["gated"])):
        arm = arm_from_ledger(ledger(name), "task_a_purified")
        if arm["test_speaker"] != audio["test_speaker"]:
            raise SystemExit(f"{name} speaker order drifted from Table 7 audio")
        vs_audio = taska.contrast({"cand": arm, "audio": audio}, "cand", "audio", seed)
        vs_joint = taska.contrast({"cand": arm, "joint": joint}, "cand", "joint", seed)
        passed = bool(
            vs_audio["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and vs_audio["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["readings"][name] = {
            "arm": taska.public(arm),
            "minus_audio": vs_audio,
            "minus_concatenation": vs_joint,
            "equation_2_passed": passed,
            "boot_seed": seed,
        }
    for name in ("crop96_iter1", "crop96_iter2", "crop96_pool", "frontend"):
        arm = arm_from_ledger(ledger(name), "task_a_purified")
        summary["readings"][name] = {
            "arm": taska.public(arm),
            "cluster_ci_95": cluster_ci(arm["fold_accuracy"], SEEDS[name]),
            "boot_seed": SEEDS[name],
        }
    if ledger("frontend").is_file():
        folds = json.loads(ledger("frontend").read_text(encoding="utf-8"))["folds"]
        summary["readings"]["frontend"]["routing_alveolar_to_labial"] = int(
            sum(f["routing_alveolar_to_labial"] for f in folds)
        )
        summary["readings"]["frontend"]["n_routing_alveolar"] = int(sum(f["n_routing_alveolar"] for f in folds))
        summary["readings"]["frontend"]["pure_alveolar_to_labial"] = summary["readings"]["frontend"]["arm"]["alveolar_to_labial"]
    compose = compose_five()
    summary["five_way"] = compose
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary["readings"][k].get("equation_2_passed", summary["readings"][k]["arm"]["pooled_accuracy"]) for k in summary["readings"]}, indent=2), flush=True)
    return summary


def compose_five() -> dict:
    place = json.loads(TASKB_JOINT.read_text(encoding="utf-8"))
    labial = json.loads(ledger("manner_labial").read_text(encoding="utf-8"))
    alveolar = json.loads(ledger("manner_alveolar").read_text(encoding="utf-8"))
    acoustic = json.loads(ledger("acoustic_five").read_text(encoding="utf-8"))
    if any(block.get("folds_completed") != 50 for block in (place, labial, alveolar, acoustic)):
        raise SystemExit("five-way compose needs 50 folds")
    cohort = load_cohort()
    y5 = np.asarray([CLASS_TO_ID[str(c)] for c in cohort["labels"]], dtype=np.int64)
    speakers = cohort["speakers"]
    folds = []
    all_true, all_pred, oracle_pred = [], [], []
    for i in range(50):
        pf, lf, af, ac = place["folds"][i], labial["folds"][i], alveolar["folds"][i], acoustic["folds"][i]
        if not (pf["test_speaker"] == lf["test_speaker"] == af["test_speaker"] == ac["test_speaker"]):
            raise SystemExit(f"compose fold {i + 1} speaker mismatch")
        test_idx = np.flatnonzero(speakers == pf["test_speaker"])
        y_true = y5[test_idx]
        if lf["y_true"] != y_true.tolist() or af["y_true"] != y_true.tolist() or ac["y_true"] != y_true.tolist():
            raise SystemExit(f"compose fold {i + 1} pair labels mismatch")
        p_place = np.asarray(pf["proba"], np.float64)
        if not np.array_equal(PLACE_OF_CLASS[y_true], np.asarray(pf["y_true"], np.int64)):
            raise SystemExit(f"compose fold {i + 1} Task B place mismatch")
        p_lab = np.asarray(lf["proba"], np.float64)
        p_alv = np.asarray(af["proba"], np.float64)
        joint = np.zeros((len(y_true), 5), np.float64)
        joint[:, CLASS_TO_ID["B_P"]] = p_place[:, 0] * p_lab[:, 0]
        joint[:, CLASS_TO_ID["M_N"]] = p_place[:, 0] * p_lab[:, 1]
        joint[:, CLASS_TO_ID["D_N"]] = p_place[:, 1] * p_alv[:, 0]
        joint[:, CLASS_TO_ID["T_D"]] = p_place[:, 1] * p_alv[:, 1]
        joint[:, CLASS_TO_ID["P_F"]] = p_place[:, 2]
        y_pred = joint.argmax(1)
        true_place = PLACE_OF_CLASS[y_true]
        p_oracle = np.zeros_like(p_place)
        p_oracle[np.arange(len(y_true)), true_place] = 1.0
        oj = np.zeros_like(joint)
        oj[:, CLASS_TO_ID["B_P"]] = p_oracle[:, 0] * p_lab[:, 0]
        oj[:, CLASS_TO_ID["M_N"]] = p_oracle[:, 0] * p_lab[:, 1]
        oj[:, CLASS_TO_ID["D_N"]] = p_oracle[:, 1] * p_alv[:, 0]
        oj[:, CLASS_TO_ID["T_D"]] = p_oracle[:, 1] * p_alv[:, 1]
        oj[:, CLASS_TO_ID["P_F"]] = p_oracle[:, 2]
        y_oracle = oj.argmax(1)
        folds.append(
            {
                "fold": i + 1,
                "test_speaker": pf["test_speaker"],
                "accuracy": float(np.mean(y_true == y_pred)),
                "oracle_accuracy": float(np.mean(y_true == y_oracle)),
                "acoustic_accuracy": float(ac["accuracy"]),
            }
        )
        all_true.append(y_true)
        all_pred.append(y_pred)
        oracle_pred.append(y_oracle)
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_pred)
    y_oracle = np.concatenate(oracle_pred)
    accs = np.asarray([f["accuracy"] for f in folds], np.float64)
    oracle_accs = np.asarray([f["oracle_accuracy"] for f in folds], np.float64)
    ac_accs = np.asarray([f["acoustic_accuracy"] for f in folds], np.float64)
    true_place = PLACE_OF_CLASS[y_true]
    lab = true_place == 0
    alv = true_place == 1
    summary = {
        "n_folds": 50,
        "n_clips": int(len(y_true)),
        "compose_speaker_equal": float(accs.mean()),
        "compose_sd": float(accs.std(ddof=1)),
        "compose_pooled": float(np.mean(y_true == y_pred)),
        "compose_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "compose_ci": cluster_ci(accs, SEEDS["compose"]),
        "acoustic_speaker_equal": float(ac_accs.mean()),
        "acoustic_sd": float(ac_accs.std(ddof=1)),
        "acoustic_pooled": float(np.mean(y_true == np.concatenate([np.asarray(f["y_pred"]) for f in acoustic["folds"]]))),
        "acoustic_ci": cluster_ci(ac_accs, SEEDS["compose"]),
        "ceiling_speaker_equal": float(oracle_accs.mean()),
        "ceiling_sd": float(oracle_accs.std(ddof=1)),
        "ceiling_pooled": float(np.mean(y_true == y_oracle)),
        "ceiling_ci": cluster_ci(oracle_accs, SEEDS["ceiling"]),
        "labial_manner_recall": float(np.mean(y_oracle[lab] == y_true[lab])) if lab.any() else 0.0,
        "alveolar_manner_recall": float(np.mean(y_oracle[alv] == y_true[alv])) if alv.any() else 0.0,
        "n_labial_routing": int(lab.sum()),
        "n_alveolar_routing": int(alv.sum()),
        "place_source": "Table 12 Task B joint",
        "manner_source": "retrained on the clean 50-fold cohort",
    }
    (OUT / "five_way.json").write_text(json.dumps({"folds": folds, "summary": summary}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def check_models(cohort: dict) -> None:
    fusion.assert_budget("film")
    fusion.assert_budget("gated")
    model = MaskedFiLM()
    a = torch.zeros(2, 6, 384)
    f = torch.zeros(2, 6, 7)
    r = torch.zeros(2, 6, 64, 64)
    io = torch.zeros(2, 6, 4)
    time_mask = torch.ones(2, 6, dtype=torch.bool)
    stem = torch.ones(2, 6, dtype=torch.bool)
    stem[:, 0] = False
    r[:, 1] = 0.2
    logits = model(a, f, r, io, time_mask, stem)
    if logits.shape != (2, 3) or not torch.isfinite(logits).all():
        raise SystemExit("FiLM masked forward failed")
    crop = MaskedPlace96()
    logits96 = crop(
        torch.zeros(1, 5, 768),
        torch.zeros(1, 5, 384),
        torch.zeros(1, 5, 9),
        torch.zeros(1, 5, 96, 96),
        torch.zeros(1, 5, 4),
        torch.zeros(1, 5, 55),
        torch.ones(1, 5, dtype=torch.bool),
        torch.tensor([[False, True, True, True, True]]),
    )
    if logits96.shape != (1, 3) or not torch.isfinite(logits96).all():
        raise SystemExit("96x96 masked forward failed")
    print(json.dumps({"check": "pass", "empty_audit": empty_audit(cohort)}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=JOBS + ("all", "score"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--check-model", action="store_true")
    args = parser.parse_args()
    require_protocol()
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = load_cohort()
    if args.check_model:
        check_models(cohort)
        return
    if args.job == "score":
        score_all()
        return
    if not torch.cuda.is_available() and args.job != "manner":
        raise SystemExit("CUDA is required")
    jobs = JOBS if args.job == "all" else (args.job,)
    for job in jobs:
        if job in ("film", "gated"):
            train_fusion(job, cohort, args.max_folds)
        elif job == "frontend":
            train_frontend(cohort, args.max_folds)
        elif job == "acoustic":
            train_acoustic(cohort, args.max_folds)
        elif job == "manner":
            train_manner(args.max_folds)
        elif job == "compose":
            compose_five()
        elif job.startswith("crop96"):
            train_crop96(job, args.max_folds)
    if args.max_folds:
        return
    if args.job == "all":
        score_all()


if __name__ == "__main__":
    main()
