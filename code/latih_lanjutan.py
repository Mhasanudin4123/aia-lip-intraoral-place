"""Dua analisis lanjutan pada split utama 50 fold (post hoc, ditulis sebelum dilatih).

A. lima_seed : arm Table 3 (audio, mouth, joint; BatchNorm2d) dengan empat seed tambahan.
   Seed 0 adalah ledger yang sudah ada. Split, inner split, CMVN, dan Equation (2) tidak berubah;
   offset seed hanya mengubah inisialisasi dan urutan batch.
B. akustik   : baseline akustik lebih kuat, Whisper-Tiny + rata-rata 12 lapis WavLM-Base+ + forman,
   arm audio (stem tidak dijalankan) dan joint, lima seed.

  python latih_lanjutan.py --smoke     # 1 fold, 1 epoch, tidak disimpan
  python latih_lanjutan.py             # latih, dapat dilanjutkan
  python latih_lanjutan.py --score
Ledger memuat nama folder anak: jangan dipublikasikan apa adanya.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
HASIL = HERE.parents[1] / "hasil"
OUT = HASIL / "lanjutan_20261226"
sys.path[:0] = [str(HASIL / "reset_pelacak"), str(HASIL), r"<PROJECT_ROOT>/P1_Inass\Scripts"]

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from torch.optim import AdamW
from torch.utils.data import DataLoader

import latih50 as L  # hasil/reset_pelacak/latih50.py

base, taska, joint, mouth = L.base, L.taska, L.joint_keep, L.mask_utama
SSL = Path(r"<PROJECT_ROOT>/P1_Inass\p0_output\features_multilayer_ssl_formant_50hz_loso51.npz")
OFFSETS = (0, 1000, 2000, 3000, 4000)
BOOT, N_BOOT = 20261340, 10000


class StrongAcoustic(joint.AudioRetainedJointEncoder):
    """Acoustic input is [Whisper-Tiny 384 ; WavLM layer mean 768]."""

    def __init__(self):
        super().__init__()
        self.whisper_proj = StrongProjection(self.whisper_proj)


class StrongProjection(nn.Module):
    def __init__(self, whisper: nn.Linear):
        super().__init__()
        self.whisper = whisper
        half = whisper.out_features
        self.wavlm = nn.Linear(768, half, bias=False)
        self.mix = nn.Linear(2 * half, half, bias=False)

    def forward(self, x):
        return self.mix(torch.cat([self.whisper(x[..., :384]), self.wavlm(x[..., 384:])], -1))


def collate_strong(batch):
    ac, fo, roi, intra, ys, times, stems = zip(*batch)
    t_max, b = max(len(k) for k in times), len(batch)
    a, f = torch.zeros(b, t_max, ac[0].shape[-1]), torch.zeros(b, t_max, 7)
    r, io = torch.zeros(b, t_max, 64, 64), torch.zeros(b, t_max, 4)
    tm, sm = torch.zeros(b, t_max, dtype=torch.bool), torch.zeros(b, t_max, dtype=torch.bool)
    for i, k in enumerate(times):
        t = len(k)
        a[i, :t], f[i, :t], r[i, :t], io[i, :t] = ac[i], fo[i], roi[i], intra[i]
        tm[i, :t], sm[i, :t] = times[i], stems[i]
    return a, f, r, io, torch.stack(ys), tm, sm


def strong_input(cohort: dict) -> np.ndarray:
    z = np.load(SSL, allow_pickle=True)
    ref = np.load(base.ARCHIVE, allow_pickle=True)
    if not np.array_equal(z["sha256"].astype(str), ref["sha256"].astype(str)):
        raise SystemExit("WavLM archive clip order differs from the training archive")
    if not np.array_equal(z["lengths"].astype(int), cohort["lengths"].astype(int)):
        raise SystemExit("WavLM lengths differ")
    states = z["wavlm_states"]
    ac = cohort["acoustic"]
    out = np.zeros((len(ac), ac.shape[1], 384 + 768), np.float32)
    out[..., :384] = ac
    for i, t in enumerate(cohort["lengths"]):
        s = np.asarray(states[i], np.float32)[: int(t)]  # T, 12, 768
        out[i, : int(t), 384:] = s.mean(axis=1)
    return out


def train_strong(path: Path, arm: str, offset: int, cohort: dict, acoustic_all: np.ndarray, smoke: bool):
    device = torch.device("cuda")
    speakers, y, lengths = cohort["speakers"], cohort["y_pure"], cohort["lengths"]
    unique = taska.roster(speakers)
    kept = [s for s in unique if s != base.THERAPIST_NAME]
    folds = json.loads(path.read_text(encoding="utf-8"))["folds"] if path.is_file() and not smoke else []
    empty = np.ones_like(cohort["empty"]) if arm == "audio" else cohort["empty"]
    for fi, spk in enumerate(kept[:1] if smoke else kept):
        if fi < len(folds):
            continue
        start = time.perf_counter()
        seed = base.SEED0 + unique.index(spk)
        base.seed_all(seed + offset)
        te = np.flatnonzero(speakers == spk)
        pool = np.flatnonzero((speakers != spk) & (speakers != base.THERAPIST_NAME))
        tr, va = base.split_inner(pool, speakers, 0.2, seed)
        ac, fo, io = base.normalize(arm, acoustic_all, cohort["formants"], cohort["intra"], lengths,
                                    speakers, tr, te, np.concatenate([tr, va, te]))
        model = StrongAcoustic().to(device)
        opt = AdamW(model.parameters(), lr=base.LR, weight_decay=base.WD)
        scaler = torch.amp.GradScaler("cuda")
        w = base.class_weights(y[tr], 3)
        load = lambda idx, shuffle: DataLoader(
            joint.JointPack(ac, fo, cohort["roi"], io, lengths, empty, y, idx), base.BATCH, shuffle,
            collate_fn=collate_strong)
        trl, val, tel = load(tr, True), load(va, False), load(te, False)
        best, state, stale, best_ep = np.inf, None, 0, 0
        for ep in range(1, (1 if smoke else base.EPOCHS) + 1):
            joint.run_epoch(model, trl, opt, w, device, True, scaler)
            loss = joint.run_epoch(model, val, opt, w, device, False)[0]
            if loss < best - 1e-6:
                best, best_ep, stale = loss, ep, 0
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
                if stale >= base.PATIENCE:
                    break
        model.load_state_dict(state)
        _, yt, logits = joint.run_epoch(model, tel, opt, w, device, False)
        pred = base.softmax(logits).argmax(1)
        print(f"akustik/{arm} s{offset // 1000} fold {fi + 1}/{len(kept)} ep={best_ep} "
              f"acc={np.mean(pred == yt):.4f} {time.perf_counter() - start:.1f}s", flush=True)
        if smoke:
            print("trainable parameters", sum(p.numel() for p in model.parameters()))
            return
        folds.append({"fold": fi + 1, "seed": int(seed + offset), "test_speaker": spk,
                      "selected_epoch": best_ep, "y_true": yt.astype(int).tolist(),
                      "y_pred": pred.astype(int).tolist()})
        path.write_text(json.dumps({"folds": folds}), encoding="utf-8")
        del model
        torch.cuda.empty_cache()


def train_table3_seed(offset: int, cohort: dict, folds: int) -> None:
    root = OUT / "lima_seed" / f"s{offset // 1000}"
    taska.OUT, mouth.OUT, joint.OUT = root / "audio", root / "mouth", root / "joint"
    for p in (taska.OUT, mouth.OUT, joint.OUT):
        p.mkdir(parents=True, exist_ok=True)
    original = base.seed_all
    base.seed_all = lambda s: original(s + offset)  # init and batch order only
    try:
        speakers = cohort["speakers"]
        unique = taska.roster(speakers)
        stamp = base.environment()
        taska.train_encoder("audio", cohort["y_pure"], speakers, unique, stamp, folds)
        mouth.train_visual("taskA", "mouth", cohort["y_pure"], cohort, folds)
        joint.train(cohort, folds)
    finally:
        base.seed_all = original


def ledgers(study: str, arm: str, k: int) -> Path:
    if study == "akustik":
        return OUT / "akustik" / f"{arm}_s{k}.json"
    if k == 0:
        return {"audio": HASIL / "cmvn_dalam" / "taskA_50" / "encoder_audio.json",
                "mouth": L.OUT / "mask_utama" / "taskA_mouth.json",
                "joint": L.OUT / "mask_utama_audio_tetap" / "taskA_joint.json"}[arm]
    root = OUT / "lima_seed" / f"s{k}" / arm
    return root / {"audio": "encoder_audio.json", "mouth": "taskA_mouth.json", "joint": "taskA_joint.json"}[arm]


def read(path: Path):
    rows = json.loads(path.read_text(encoding="utf-8"))["folds"]
    if len(rows) != 50:
        raise SystemExit(f"{path} has {len(rows)} folds")
    true = [np.asarray(r["y_true"]) for r in rows]
    pred = [np.asarray(r["y_pred"]) if "y_pred" in r else np.asarray(r["proba"]).argmax(1) for r in rows]
    names = [r["test_speaker"] for r in rows]
    m = [taska.fold_metrics(t, p) for t, p in zip(true, pred)]
    return names, [t.tolist() for t in true], {
        "acc": np.array([x["place_accuracy"] for x in m]), "f1": np.array([x["macro_f1"] for x in m]),
        "a2l": np.array([x["alveolar_to_labial"] for x in m], float),
        "pooled": float(np.mean(np.concatenate(true) == np.concatenate(pred)))}


def contrast(a: dict, b: dict) -> dict:
    rng = np.random.default_rng(BOOT)
    idx = rng.integers(0, 50, (N_BOOT, 50))
    out = {}
    for key in ("acc", "f1"):
        d = a[key] - b[key]
        lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
        out[key] = {"delta": float(d.mean()), "ci": [float(lo), float(hi)],
                    "d": float(d.mean() / d.std(ddof=1)), "p": float(wilcoxon(d).pvalue)}
    out["equation_2"] = bool(out["acc"]["ci"][0] > 0 and out["f1"]["delta"] >= 0.05)
    return out


def score() -> None:
    result = {}
    for study, arms in (("lima_seed", ("audio", "mouth", "joint")), ("akustik", ("audio", "joint"))):
        data = {}
        order = None
        for arm in arms:
            for k in range(5):
                names, true, met = read(ledgers(study, arm, k))
                order = order or (names, true)
                if (names, true) != order:
                    raise SystemExit(f"{study} {arm} s{k}: folds not aligned")
                data[arm, k] = met
        mean = {arm: {key: np.mean([data[arm, k][key] for k in range(5)], axis=0)
                      for key in ("acc", "f1", "a2l", "pooled")} for arm in arms}
        out = {"arms": {arm: {"acc": float(v["acc"].mean()), "acc_sd": float(v["acc"].std(ddof=1)),
                              "f1": float(v["f1"].mean()), "pooled": float(v["pooled"]),
                              "a2l": float(v["a2l"].sum()),
                              "acc_per_seed": [float(data[arm, k]["acc"].mean()) for k in range(5)]}
                        for arm, v in mean.items()}}
        out["joint-audio"] = contrast(mean["joint"], mean["audio"])
        out["joint-audio_per_seed"] = [contrast(data["joint", k], data["audio", k]) for k in range(5)]
        if "mouth" in arms:
            out["mouth-audio"] = contrast(mean["mouth"], mean["audio"])
        result[study] = out
    (OUT / "ringkasan.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        score()
        return
    if torch.__version__ != "2.6.0+cu124" or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    L.inner.patch_cmvn()
    cohort = L.install_cohort()
    (OUT / "akustik").mkdir(parents=True, exist_ok=True)
    if args.smoke:
        train_strong(OUT / "smoke.json", "joint", 0, cohort, strong_input(cohort), True)
        return
    lock = OUT / "protokol_terkunci.json"
    if not lock.is_file():
        lock.write_text(json.dumps({
            "locked_on": datetime.now().isoformat(timespec="seconds"),
            "status": "post hoc; written after the single-seed folder-split and child-grouped results were seen",
            "split": "locked 50-folder split, seeds and inner splits",
            "seed_offsets": list(OFFSETS),
            "lima_seed": "Table 3 arms; fold metrics averaged over five seeds",
            "akustik": "Whisper-Tiny + mean of 12 WavLM-Base+ layers + formants; audio (stem never run) and joint",
            "primary_contrast": "joint minus audio", "gain_rule": "Equation (2)",
            "report_all_runs": True, "bootstrap_seed": BOOT,
        }, indent=2), encoding="utf-8")
    for offset in OFFSETS[1:]:
        print(f"== lima_seed offset {offset}", flush=True)
        train_table3_seed(offset, cohort, 0)
    ssl = strong_input(cohort)
    for offset in OFFSETS:
        for arm in ("audio", "joint"):
            train_strong(OUT / "akustik" / f"{arm}_s{offset // 1000}.json", arm, offset, cohort, ssl, False)
    print("SELESAI", flush=True)
    score()


if __name__ == "__main__":
    main()
