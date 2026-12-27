"""Automatic acoustic onset per clip, and RQ1 recomputed at that onset.

Energy detector, NOT validated by hand: treat the numbers as a diagnostic.
Reads source clips and the stored lip-ratio archive; writes only two new files.

  VE_KingSaud/Scripts/python.exe revisi_JKSU/penghambat_20261225/onset.py
"""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
INASS = Path(r"<PROJECT_ROOT>/P1_Inass")
ARCHIVE = INASS / "p0_output" / "features_mouth_roi_intraoral_50hz_loso51.npz"
CLEAN = ROOT / "hasil" / "reset_pelacak" / "arsip_bersih.npz"
MANIFEST = INASS / "manifest" / "manifest_internal.csv"
SR, SEED, B = 16000, 20261225, 10000


def decode(path: Path) -> np.ndarray:
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(path),
           "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    out = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.int16).astype(np.float32) / 32768.0


def window(wav: np.ndarray) -> np.ndarray:
    """Same highest-energy 5 s window as the feature extraction."""
    size = 5 * SR
    if wav.size <= size:
        return wav
    win, hop = SR // 2, SR // 4
    energy = [float(np.mean(wav[s:s + win] ** 2)) for s in range(0, wav.size - win + 1, hop)]
    center = int(np.argmax(energy)) * hop + win // 2
    end = min(wav.size, max(0, center - size // 2) + size)
    return wav[max(0, end - size):end]


def onset_seconds(wav: np.ndarray) -> float | None:
    """First run of 3 frames (25 ms / 10 ms) above max(floor + 10 dB, peak - 25 dB)."""
    n, hop = int(0.025 * SR), int(0.010 * SR)
    if wav.size < n + 2 * hop:
        return None
    db = np.array([10 * np.log10(np.mean(wav[s:s + n] ** 2) + 1e-10)
                   for s in range(0, wav.size - n + 1, hop)])
    above = db > max(np.percentile(db, 10) + 10, db.max() - 25)
    for i in range(len(above) - 2):
        if above[i:i + 3].all():
            return i * hop / SR
    return None


def find(rel: str) -> Path:
    for root in (INASS, Path(r"<PROJECT_ROOT>/twRSJ")):
        if (root / rel).is_file():
            return root / rel
    return Path(rel)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    s = ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2)
    return float((a.mean() - b.mean()) / np.sqrt(s))


def with_ci(x, g1, g2, groups) -> dict:
    rng = np.random.default_rng(SEED)
    ids = np.unique(groups)
    members = {k: np.flatnonzero(groups == k) for k in ids}
    stat = []
    for _ in range(B):
        idx = np.concatenate([members[k] for k in rng.choice(ids, len(ids))])
        a, b = x[idx][g1[idx]], x[idx][g2[idx]]
        if len(a) > 1 and len(b) > 1:
            stat.append(cohens_d(a, b))
    return {"d": cohens_d(x[g1], x[g2]), "n": [int(g1.sum()), int(g2.sum())],
            "ci95": [float(v) for v in np.percentile(stat, [2.5, 97.5])]}


def main() -> None:
    z = np.load(ARCHIVE, allow_pickle=True)
    sha, spk = z["sha256"].astype(str), z["speakers"].astype(str)
    paths, lengths = z["paths"].astype(str), z["lengths"].astype(int)
    ratio = np.load(CLEAN)["ratio40"]
    rows = {r["sha256"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))}

    onset = np.full(len(sha), np.nan)
    fixed = np.full(len(sha), np.nan)
    at = np.full(len(sha), np.nan)
    before = np.full(len(sha), np.nan)
    for i, p in enumerate(paths):
        t = onset_seconds(window(decode(find(p))))
        fixed[i] = ratio[i, :min(4, lengths[i])].mean()
        if t is not None:
            onset[i] = t
            k = min(int(round(t * 50)), lengths[i] - 1)
            at[i] = ratio[i, k:min(k + 4, lengths[i])].mean()
            # lip closure of a stop precedes its burst, so also look just before onset
            before[i] = ratio[i, max(0, k - 4):max(k, 1)].mean()

    with open(HERE / "onset_per_klip.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["recording_id", "onset_otomatis_s", "onset_manual_s"])
        for s, t in zip(sha, onset):
            w.writerow([s[:16], "" if np.isnan(t) else f"{t:.2f}", ""])

    primary = np.array(["terapis" not in s.lower() for s in spk])
    ok = primary & ~np.isnan(onset)
    phon = np.array([rows[s]["phoneme"] for s in sha])
    groups = np.array([rows[s]["participant_group"] for s in sha])[ok]
    q = onset[ok]
    report = {
        "klip_utama": int(primary.sum()), "onset_terdeteksi": int(ok.sum()),
        "onset_detik_kuartil": [float(v) for v in np.percentile(q, [25, 50, 75])],
        "proporsi_onset_setelah_80ms": float(np.mean(q > 0.08)),
        "proporsi_onset_setelah_200ms": float(np.mean(q > 0.2)),
    }
    ph = phon[ok]
    contrasts = {
        "alveolar_minus_labial": (np.isin(ph, list("TDN")), np.isin(ph, list("BPM"))),
        "m_minus_bp": (ph == "M", np.isin(ph, list("BP"))),
    }
    for name, (g1, g2) in contrasts.items():
        report[name] = {"empat_frame_pertama": with_ci(fixed[ok], g1, g2, groups),
                        "pada_onset_otomatis": with_ci(at[ok], g1, g2, groups),
                        "80ms_sebelum_onset": with_ci(before[ok], g1, g2, groups)}
    (HERE / "onset.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
