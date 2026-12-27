"""Color-stem sensitivity on the primary Task A 50-fold cohort.

Locked in hasil/warna_spasial/protokol_terkunci.json before any fold is
scored. Table 7 remains the primary test. Equation (2) is unchanged.

RGB, CIELAB, and HSV crops are 64x64x3. The grayscale 4x4 arm is the
spatial comparator for the RGB 4x4 arm. Each color or grid setting retrains
audio, mouth, and joint, because the first convolution changes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base
from latih_mask_empty import load_cohort
from latih_mask_utama import empty_audit

ROOT = base.ROOT
OUT = ROOT / "hasil" / "warna_spasial"
PROTOCOL = OUT / "protokol_terkunci.json"
THERAPIST = base.THERAPIST_NAME
REQUIRED_TORCH = "2.6.0+cu124"
TABLE7 = ROOT / "hasil" / "mask_utama_audio_tetap" / "taskA_joint.json"
D = 64
SETTINGS = {
    "rgb_1x1": {"space": "rgb", "channels": 3, "pool": 1},
    "lab_1x1": {"space": "lab", "channels": 3, "pool": 1},
    "hsv_1x1": {"space": "hsv", "channels": 3, "pool": 1},
    "gray_4x4": {"space": "gray", "channels": 1, "pool": 4},
    "rgb_4x4": {"space": "rgb", "channels": 3, "pool": 4},
}
MODES = ("audio", "mouth", "joint")


class ColorVisualStem(nn.Module):
    def __init__(self, in_channels: int, pool: int, d_model: int = D):
        super().__init__()
        self.in_channels = in_channels
        self.pool_size = pool
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 4, 5, stride=4, padding=1, bias=False),
            nn.BatchNorm2d(4),
            nn.GELU(),
            nn.Conv2d(4, 8, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((pool, pool))
        self.intra = nn.Linear(4, 8, bias=False)
        visual_dim = 8 * pool * pool
        self.proj = nn.Linear(visual_dim + 8, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, roi, intra):
        if roi.ndim == 4:
            b, t, h, w = roi.shape
            x = roi.reshape(b * t, 1, h, w)
        elif roi.ndim == 5:
            b, t, h, w, c = roi.shape
            if c != self.in_channels:
                raise RuntimeError(f"expected {self.in_channels} channels, found {c}")
            x = roi.reshape(b * t, h, w, c).permute(0, 3, 1, 2)
        else:
            raise RuntimeError(f"roi rank {roi.ndim} is not supported")
        feat = self.cnn(x.float())
        if tuple(feat.shape[-2:]) != (8, 8):
            raise RuntimeError(f"visual map {tuple(feat.shape)} is not 8x8")
        pooled = self.pool(feat).flatten(1).view(b, t, -1)
        return self.norm(self.proj(torch.cat([pooled, self.intra(intra)], dim=-1)))


class ColorPlaceEncoder(nn.Module):
    def __init__(self, in_channels: int, pool: int):
        super().__init__()
        self.whisper_proj = nn.Linear(384, 32, bias=False)
        self.formant_proj = nn.Linear(7, 16, bias=False)
        self.audio_fuse = nn.Linear(48, D, bias=False)
        self.audio_norm = nn.LayerNorm(D)
        self.visual = ColorVisualStem(in_channels, pool, D)
        self.fuse = nn.Linear(2 * D, D, bias=False)
        self.fuse_norm = nn.LayerNorm(D)
        layer = nn.TransformerEncoderLayer(
            d_model=D, nhead=4, dim_feedforward=D, dropout=0.1,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.dw = nn.Conv1d(D, D, kernel_size=7, padding=3, groups=D, bias=False)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, 3)
        self.in_channels = in_channels
        self.pool = pool

    def encode_visual(self, roi, intra, stem_mask):
        b, t = roi.shape[:2]
        v = roi.new_zeros(b, t, D)
        flat = stem_mask.reshape(-1)
        if bool(flat.any()):
            if roi.ndim == 4:
                roi_v = roi.reshape(b * t, roi.shape[-2], roi.shape[-1])[flat].unsqueeze(1)
            else:
                roi_v = roi.reshape(b * t, roi.shape[-3], roi.shape[-2], roi.shape[-1])[flat].unsqueeze(1)
            intra_v = intra.reshape(b * t, intra.shape[-1])[flat].unsqueeze(1)
            coded = self.visual(roi_v, intra_v).squeeze(1)
            idx = flat.nonzero(as_tuple=False).squeeze(1)
            v = v.reshape(b * t, D).index_copy(0, idx, coded.to(dtype=v.dtype)).view(b, t, D)
        return v

    def forward(self, acoustic, formants, roi, intra, time_mask, stem_mask, temporal_mask):
        a = self.audio_norm(
            self.audio_fuse(torch.cat([self.whisper_proj(acoustic), self.formant_proj(formants)], -1))
        )
        v = self.encode_visual(roi, intra, stem_mask)
        h = self.fuse_norm(self.fuse(torch.cat([a, v], -1)))
        gate = temporal_mask.to(dtype=h.dtype).unsqueeze(-1)
        h = h * gate
        h = h + self.dw(h.transpose(1, 2)).transpose(1, 2)
        h = h * gate
        h = self.encoder(h, src_key_padding_mask=~temporal_mask)
        h = self.norm(h)
        pooled = (h * gate).sum(1) / gate.sum(1).clamp_min(1.0)
        return self.head(pooled)


def n_params(in_channels: int, pool: int) -> int:
    return sum(p.numel() for p in ColorPlaceEncoder(in_channels, pool).parameters())


def load_crops(space: str, lengths: np.ndarray) -> np.ndarray:
    if space == "gray":
        z = np.load(base.CROP_ARCHIVE, allow_pickle=True)
        roi = z["mouth_roi"]
        if roi.shape[:2] != (len(lengths), int(lengths.max())):
            raise SystemExit(f"gray crop shape {roi.shape} drifted")
        return roi
    path = OUT / f"crop64_{space}.npz"
    if not path.is_file():
        raise SystemExit(f"missing color archive {path}")
    z = np.load(path, allow_pickle=True)
    crop = z["crop"]
    if crop.shape[0] != len(lengths) or crop.shape[-1] != 3:
        raise SystemExit(f"{space} archive shape {crop.shape} drifted")
    return crop


def crop_tensor(roi_clip: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(roi_clip.astype(np.float32) / 255.0)
    return tensor


class ColorPack:
    def __init__(self, ac, fo, roi, intra, lengths, empty, y_place, indices, mode):
        self.ac = ac
        self.fo = fo
        self.roi = roi
        self.intra = intra
        self.lengths = lengths
        self.empty = empty
        self.y = y_place
        self.indices = np.asarray(indices, np.int64)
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
            roi = torch.zeros((t,) + tuple(self.roi.shape[2:]), dtype=torch.float32)
            intra = torch.zeros(t, 4)
            time_keep = torch.ones(t, dtype=torch.bool)
            stem_keep = torch.ones(t, dtype=torch.bool)
            temporal_keep = torch.ones(t, dtype=torch.bool)
        else:
            roi = crop_tensor(self.roi[idx, :t])
            intra = torch.from_numpy(self.intra[idx, :t].astype(np.float32))
            time_keep = torch.ones(t, dtype=torch.bool)
            stem_keep = torch.from_numpy(~self.empty[idx, :t])
            if self.mode == "mouth":
                temporal_keep = stem_keep.clone()
            else:
                temporal_keep = time_keep.clone()
            if int(stem_keep.sum()) < 1:
                raise RuntimeError(f"clip {idx} lost every frame under the empty-crop mask")
        y = torch.tensor(int(self.y[idx]), dtype=torch.long)
        return acoustic, formants, roi, intra, y, time_keep, stem_keep, temporal_keep


def collate_color(batch):
    ac, fo, roi, intra, ys, times, stems, temps = zip(*batch)
    lens = [int(k.shape[0]) for k in times]
    t_max, b = max(lens), len(batch)
    a = torch.zeros(b, t_max, 384)
    f = torch.zeros(b, t_max, 7)
    r = torch.zeros((b, t_max) + tuple(roi[0].shape[1:]), dtype=torch.float32)
    io = torch.zeros(b, t_max, 4)
    time_mask = torch.zeros(b, t_max, dtype=torch.bool)
    stem_mask = torch.zeros(b, t_max, dtype=torch.bool)
    temporal_mask = torch.zeros(b, t_max, dtype=torch.bool)
    for i, t in enumerate(lens):
        a[i, :t] = ac[i]
        f[i, :t] = fo[i]
        r[i, :t] = roi[i]
        io[i, :t] = intra[i]
        time_mask[i, :t] = times[i]
        stem_mask[i, :t] = stems[i]
        temporal_mask[i, :t] = temps[i]
    return a, f, r, io, torch.stack(ys), time_mask, stem_mask, temporal_mask


def run_epoch(model, loader, opt, weights, device, train, scaler=None):
    model.train(train)
    total, n = 0.0, 0
    logits_all, y_all = [], []
    use_amp = device.type == "cuda"
    for batch in loader:
        tensors = [t.to(device, non_blocking=True) for t in batch]
        a, f, r, io, y, time_mask, stem_mask, temporal_mask = tensors
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(a, f, r, io, time_mask, stem_mask, temporal_mask)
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


def ledger_path(setting: str, mode: str) -> Path:
    return OUT / f"{setting}_{mode}.json"


def read_folds(setting: str, mode: str) -> list:
    path = ledger_path(setting, mode)
    if not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("setting") != setting or payload.get("mode") != mode:
        raise SystemExit(f"{path.name} setting or mode mismatch")
    if payload.get("torch") != REQUIRED_TORCH:
        raise SystemExit(f"{path.name} torch build drifted")
    return list(payload.get("folds", []))


def write_ledger(setting: str, mode: str, folds: list, meta: dict) -> None:
    payload = {
        "setting": setting,
        "mode": mode,
        "cohort": "taskA",
        "label_set": "task_a_purified",
        "torch": REQUIRED_TORCH,
        "folds_completed": len(folds),
        "folds": folds,
        **meta,
    }
    ledger_path(setting, mode).write_text(json.dumps(payload), encoding="utf-8")


def train_setting(setting: str, mode: str, cohort: dict, roi: np.ndarray, max_folds: int) -> None:
    spec = SETTINGS[setting]
    device = torch.device("cuda")
    params = n_params(spec["channels"], spec["pool"])
    speakers = cohort["speakers"]
    y_place = cohort["y_pure"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != THERAPIST]
    if max_folds:
        kept = kept[:max_folds]
    folds = read_folds(setting, mode)
    print(f"resume {setting}/{mode} from {len(folds)} folds params={params}", flush=True)
    seed_of = {spk: base.SEED0 + fi for fi, spk in enumerate(unique)}
    acoustic, formants, intra = cohort["acoustic"], cohort["formants"], cohort["intra"]
    lengths = cohort["lengths"]
    meta = {
        "space": spec["space"],
        "channels": spec["channels"],
        "pool": spec["pool"],
        "n_params": params,
        "empty_frame_rule": (
            "audio_unmasked" if mode == "audio"
            else "stem_and_temporal" if mode == "mouth"
            else "stem_only_audio_retained"
        ),
    }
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
        model = ColorPlaceEncoder(spec["channels"], spec["pool"]).to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = base.class_weights(y_place[tr_idx], 3)
        pack = lambda idx, mode=mode: ColorPack(
            ac_n, fo_n, roi, io_n, lengths, cohort["empty"], y_place, idx, mode
        )
        loaders = {
            "tr": DataLoader(pack(tr_idx), base.BATCH, True, collate_fn=collate_color, pin_memory=True),
            "va": DataLoader(pack(va_idx), base.BATCH, False, collate_fn=collate_color, pin_memory=True),
            "te": DataLoader(pack(test_idx), base.BATCH, False, collate_fn=collate_color, pin_memory=True),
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
            raise SystemExit(f"{setting}/{mode} fold {fi + 1} produced no validation loss")
        model.load_state_dict(best_state)
        _, yt, logits = run_epoch(model, loaders["te"], opt, weights, device, False)
        if not np.array_equal(yt, y_place[test_idx]):
            raise SystemExit(f"{setting}/{mode} fold {fi + 1} prediction order mismatch")
        proba = base.softmax(logits)
        pred = proba.argmax(1)
        metrics = taska.fold_metrics(yt, pred)
        elapsed = time.perf_counter() - started
        print(
            f"{setting}/{mode} fold {fi + 1}/{len(kept)} seed={seed} ep={best_ep} "
            f"acc={metrics['place_accuracy']:.4f} f1={metrics['macro_f1']:.4f} {elapsed:.1f}s",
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
        write_ledger(setting, mode, folds, meta)
        del model
        torch.cuda.empty_cache()


def arm_from_rows(name: str, rows: list) -> dict:
    y_true = np.concatenate([np.asarray(r["y_true"], np.int64) for r in rows])
    y_pred = np.concatenate([np.asarray(r["y_pred"], np.int64) for r in rows])
    checked = []
    for row in rows:
        metrics = taska.fold_metrics(np.asarray(row["y_true"], np.int64), np.asarray(row["y_pred"], np.int64))
        if abs(metrics["place_accuracy"] - float(row["place_accuracy"])) > 1e-9:
            raise SystemExit(f"{name} fold {row['fold']} accuracy does not match stored labels")
        item = dict(row)
        item.update(metrics)
        checked.append(item)
    return taska.arm_block(name, checked, y_true, y_pred)


def load_setting_arms(setting: str) -> dict:
    arms = {}
    for mode in MODES:
        payload = json.loads(ledger_path(setting, mode).read_text(encoding="utf-8"))
        if payload.get("folds_completed") != 50:
            raise SystemExit(f"{setting}/{mode} is not a finished 50-fold run")
        arms[mode] = arm_from_rows(f"{setting}_{mode}", payload["folds"])
    order = arms["audio"]["test_speaker"]
    for mode in ("mouth", "joint"):
        if arms[mode]["test_speaker"] != order:
            raise SystemExit(f"{setting}/{mode} speaker order drifted")
    return arms


def equation_2(contrast: dict) -> bool:
    return bool(
        contrast["speaker_equal_accuracy"]["ci_entirely_above_zero"]
        and contrast["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
    )


def compare() -> dict:
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol lock is missing")
    seeds = protocol["bootstrap_seeds"]
    table7_joint = arm_from_rows(
        "table7_joint", json.loads(TABLE7.read_text(encoding="utf-8"))["folds"]
    )
    summary = {
        "analysis": "color_stem_sensitivity_taskA_50fold",
        "replaces_table_7": False,
        "equation_2_unchanged": True,
        "settings": {},
        "contrasts": {},
    }
    loaded = {}
    for setting in SETTINGS:
        loaded[setting] = load_setting_arms(setting)
        crop = taska.contrast(loaded[setting], "joint", "audio", seeds[f"{setting}_joint_minus_audio"])
        mouth_gap = taska.contrast(loaded[setting], "mouth", "audio", seeds[f"{setting}_joint_minus_audio"])
        summary["settings"][setting] = {
            "n_params": n_params(SETTINGS[setting]["channels"], SETTINGS[setting]["pool"]),
            "arms": {mode: taska.public(loaded[setting][mode]) for mode in MODES},
            "joint_minus_audio": crop,
            "mouth_minus_audio": mouth_gap,
            "equation_2_passed": equation_2(crop),
        }
    for space, seed_key in (
        ("rgb_1x1", "rgb_1x1_joint_minus_table7_joint"),
        ("lab_1x1", "lab_1x1_joint_minus_table7_joint"),
        ("hsv_1x1", "hsv_1x1_joint_minus_table7_joint"),
    ):
        pair = {
            "joint": loaded[space]["joint"],
            "table7": table7_joint,
        }
        summary["contrasts"][seed_key] = taska.contrast(pair, "joint", "table7", seeds[seed_key])
    pair = {"rgb": loaded["rgb_4x4"]["joint"], "gray": loaded["gray_4x4"]["joint"]}
    summary["contrasts"]["rgb_4x4_joint_minus_gray_4x4_joint"] = taska.contrast(
        pair, "rgb", "gray", seeds["rgb_4x4_joint_minus_gray_4x4_joint"]
    )
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    paper = {}
    for setting, block in summary["settings"].items():
        joint = block["arms"]["joint"]
        audio = block["arms"]["audio"]
        paper[setting] = {
            "params": block["n_params"],
            "audio_fold_mean_pct": round(audio["speaker_equal_accuracy"] * 100, 2),
            "joint_fold_mean_pct": round(joint["speaker_equal_accuracy"] * 100, 2),
            "joint_pooled_pct": round(joint["pooled_accuracy"] * 100, 2),
            "joint_macro_f1": round(joint["speaker_equal_macro_f1"], 3),
            "alveolar_to_labial": f"{joint['alveolar_to_labial']}/{joint['alveolar_n']}",
            "acc_delta_points": round(block["joint_minus_audio"]["speaker_equal_accuracy"]["mean_delta"] * 100, 2),
            "acc_ci": [round(x * 100, 2) for x in block["joint_minus_audio"]["speaker_equal_accuracy"]["cluster_ci_95"]],
            "macro_f1_delta": round(block["joint_minus_audio"]["macro_f1"]["mean_delta"], 3),
            "equation_2_passed": block["equation_2_passed"],
        }
    (OUT / "angka_naskah.json").write_text(json.dumps(paper, indent=2), encoding="utf-8")
    print(json.dumps(paper, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=tuple(SETTINGS) + ("all",), default="all")
    parser.add_argument("--mode", choices=MODES + ("all",), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if not PROTOCOL.exists():
        raise SystemExit("protocol lock is missing")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("protocol was not locked before scoring")
    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.compare_only:
        compare()
        return
    cohort = load_cohort()
    empty_audit(cohort)
    settings = list(SETTINGS) if args.setting == "all" else [args.setting]
    modes = list(MODES) if args.mode == "all" else [args.mode]
    cache = {}
    for setting in settings:
        space = SETTINGS[setting]["space"]
        if space not in cache:
            cache[space] = load_crops(space, cohort["lengths"])
        for mode in modes:
            train_setting(setting, mode, cohort, cache[space], args.max_folds)
    if not args.max_folds and args.setting == "all" and args.mode == "all":
        compare()


if __name__ == "__main__":
    main()
