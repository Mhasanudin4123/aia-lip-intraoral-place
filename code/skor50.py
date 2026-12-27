"""Score the 50-fold visual arms retrained on the per-clip re-extraction."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_50fold_taskA as taska
import latih_ablasi_seragam as base

OUT = HERE / "utama50"
OLD = HERE.parent
BOOT = 20261330
AUDIO = {
    "audio": OLD / "cmvn_dalam" / "taskA_50" / "encoder_audio.json",
    "audio_gn": OLD / "cmvn_dalam" / "groupnorm_taskA" / "audio.json",
    "audio_onset": OLD / "cmvn_dalam" / "onset_pool" / "taskA_audio.json",
    "audio_oacma": OLD / "cmvn_dalam" / "oacma" / "taskA_audio.json",
    "audio_taskb": OLD / "cmvn_dalam" / "ablasi_tanpa_terapis" / "audio.json",
    "fa_audio": OLD / "fusi_autoavsr" / "audio.json",
}
NEW = {
    "mouth": OUT / "mask_utama" / "taskA_mouth.json",
    "joint": OUT / "mask_utama_audio_tetap" / "taskA_joint.json",
    "mouth_crop_only": OUT / "ablasi_crop_tanpa_vektor" / "taskA_mouth.json",
    "joint_crop_only": OUT / "ablasi_crop_tanpa_vektor" / "taskA_joint.json",
    "mouth_gn": OUT / "groupnorm_taskA" / "mouth_masked.json",
    "joint_gn": OUT / "groupnorm_taskA" / "joint_masked.json",
    "mouth_onset": OUT / "onset_pool" / "taskA_mouth.json",
    "joint_onset": OUT / "mask_utama_audio_tetap" / "onset_taskA_joint.json",
    "mouth_oacma": OUT / "oacma" / "taskA_mouth.json",
    "joint_oacma": OUT / "oacma" / "taskA_joint.json",
    "mouth_taskb": OUT / "mask_utama" / "taskB_mouth.json",
    "joint_taskb": OUT / "mask_utama_audio_tetap" / "taskB_joint.json",
    "film": OUT / "unifikasi_50" / "film.json",
    "gated": OUT / "unifikasi_50" / "gated.json",
    "head": OUT / "unifikasi_50" / "frontend.json",
    "fa_visual": OUT / "fusi_autoavsr" / "visual.json",
    "fa_fusion": OUT / "fusi_autoavsr" / "fusion.json",
    "crop96_iter1": OUT / "unifikasi_50" / "crop96_iter1.json",
    "crop96_iter2": OUT / "unifikasi_50" / "crop96_iter2.json",
    "crop96_pool": OUT / "unifikasi_50" / "crop96_pool.json",
    "mouth3d": OUT / "taskA_50" / "mouth3d.json",
    "mouth_unmasked": OUT / "taskA_50" / "encoder_mouth.json",
    "joint_unmasked": OUT / "taskA_50" / "encoder_joint.json",
    "mouth_gn_unmasked": OUT / "groupnorm_taskA" / "mouth_unmasked.json",
    "joint_gn_unmasked": OUT / "groupnorm_taskA" / "joint_unmasked.json",
}


def rows_of(path: Path) -> list:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["folds"]


def block(name: str, path: Path) -> dict:
    rows = rows_of(path)
    if len(rows) != 50:
        raise SystemExit(f"{name} has {len(rows)} folds")
    true = [np.asarray(r["y_true"], np.int64) for r in rows]
    if name == "audio_taskb":
        # This stored ledger keeps five-way pair labels with three place outputs.
        place_of_class = np.asarray([0, 0, 1, 2, 1], np.int64)
        true = [place_of_class[t] for t in true]
    if "proba" in rows[0]:
        pred = [np.asarray(r["proba"]).argmax(1) for r in rows]
    else:
        pred = [np.asarray(r["y_pred"], np.int64) for r in rows]
    built = []
    for row, yt, yp in zip(rows, true, pred):
        item = dict(row)
        item.update(taska.fold_metrics(yt, yp))
        built.append(item)
    return taska.arm_block(name, built, np.concatenate(true), np.concatenate(pred))


def main() -> None:
    arms = {}
    missing = []
    for name, path in {**AUDIO, **NEW}.items():
        if path.is_file() and len(rows_of(path)) == 50:
            arms[name] = block(name, path)
        else:
            missing.append(name)
    pairs = [
        ("joint", "audio"),
        ("mouth", "audio"),
        ("joint_crop_only", "audio"),
        ("joint_unmasked", "audio"),
        ("joint_gn", "audio_gn"),
        ("joint_gn_unmasked", "audio_gn"),
        ("joint_onset", "audio_onset"),
        ("joint_oacma", "audio_oacma"),
        ("joint_taskb", "audio_taskb"),
        ("film", "audio"),
        ("gated", "audio"),
        ("fa_fusion", "fa_audio"),
        ("fa_fusion", "audio"),
        ("fa_fusion", "joint"),
        ("head", "audio"),
        ("mouth3d", "audio"),
    ]
    summary = {"missing": missing, "arms": {k: taska.public(v) for k, v in arms.items()}, "contrasts": {}}
    for left, right in pairs:
        if left not in arms or right not in arms:
            continue
        if arms[left]["test_speaker"] != arms[right]["test_speaker"]:
            raise SystemExit(f"speaker order differs: {left} vs {right}")
        c = taska.contrast(arms, left, right, BOOT)
        c["equation_2_passed"] = bool(
            c["speaker_equal_accuracy"]["ci_entirely_above_zero"]
            and c["macro_f1"]["mean_delta"] >= base.F1_GAIN_MIN
        )
        summary["contrasts"][f"{left}-{right}"] = c
    (OUT / "ringkasan.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, arm in summary["arms"].items():
        print(
            f"SKOR {name:16s} acc={arm['speaker_equal_accuracy']*100:.2f} "
            f"f1={arm['speaker_equal_macro_f1']:.3f} pooled={arm['pooled_accuracy']*100:.2f} "
            f"alv2lab={arm['alveolar_to_labial']}/{arm['alveolar_n']}"
        )
    for name, c in summary["contrasts"].items():
        s, f = c["speaker_equal_accuracy"], c["macro_f1"]
        lo, hi = s["cluster_ci_95"]
        print(
            f"BEDA {name:24s} dacc={s['mean_delta']*100:+.2f} [{lo*100:+.2f},{hi*100:+.2f}] "
            f"dF1={f['mean_delta']:+.3f} eq2={c['equation_2_passed']}"
        )
    if missing:
        print("MISSING", missing)


if __name__ == "__main__":
    main()
