"""Retrain the visual arms of Tables 7-12 on the per-clip re-extraction.

The 50-folder split, seeds, inner-training-only CMVN, architectures, and
Equation (2) stay those of the locked tables. Only the crop, the lip ratio,
the colour proxies, and the empty-frame mask change. Audio arms that never
read a crop are not retrained. The Auto-AVSR frontend reads the features
already encoded from the same 40-point crops.

  python latih50.py --job table7
  python latih50.py --job all
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import numpy as np
import torch

import kohort
import latih_50fold_taskA as taska
import latih_ablasi_crop_tanpa_vektor as crop_only
import latih_ablasi_seragam as base
import latih_cmvn_dalam as inner
import latih_fusi_autoavsr_whisper as fusi
import latih_groupnorm_taskA as groupnorm
import latih_joint_audio_tetap as joint_keep
import latih_joint_audio_tetap_lanjutan as joint_more
import latih_mask_empty as mask_empty
import latih_mask_utama as mask_utama
import latih_oacma as oacma
import latih_onset_pool as onset
import latih_unifikasi_50fold as uni
import loso51_mouth_roi_3dcnn_arm as mouth3d_mod
from latih_joint_audio_tetap import AudioRetainedJointEncoder
from latih_joint_audio_tetap_lanjutan import AudioRetainedOnsetEncoder

OUT = HERE / "utama50"
FEATS = HERE / "autoavsr_feats_bersih.npz"
JOBS = (
    "table7",
    "unmasked",
    "crop_only",
    "groupnorm",
    "onset",
    "oacma",
    "taskb",
    "fusion",
    "frontend",
    "crop96",
    "mouth3d",
    "compose",
)
LOCKED_UNI = HERE.parent / "cmvn_dalam" / "unifikasi_50"
_load_arrays = base.load_arrays


def install_cohort() -> dict:
    cohort = kohort.load_clean()
    loader = kohort.load_clean
    mask_empty.load_cohort = loader
    mask_utama.load_cohort = loader
    onset.load_cohort = loader
    oacma.load_cohort = loader
    joint_keep.load_cohort = loader
    joint_more.load_cohort = loader
    groupnorm.load_cohort = loader
    crop_only.load_cohort = loader
    fusi.load_cohort = loader
    uni.load_cohort = loader
    base.load_arrays = load_arrays_clean
    frames = int(cohort["empty"].sum())
    clips = int(cohort["empty"].any(1).sum())
    for module in (mask_empty, mask_utama, onset, oacma):
        module.EXPECTED_EMPTY_FRAMES = frames
        module.EXPECTED_EMPTY_CLIPS = clips
    return cohort


def redirect() -> None:
    mapping = {
        taska: OUT / "taskA_50",
        mask_utama: OUT / "mask_utama",
        joint_keep: OUT / "mask_utama_audio_tetap",
        joint_more: OUT / "mask_utama_audio_tetap",
        groupnorm: OUT / "groupnorm_taskA",
        crop_only: OUT / "ablasi_crop_tanpa_vektor",
        onset: OUT / "onset_pool",
        oacma: OUT / "oacma",
        uni: OUT / "unifikasi_50",
    }
    for module, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        module.OUT = path
    groupnorm.PROTOCOL = OUT / "groupnorm_taskA" / "protokol_terkunci.json"
    crop_only.PROTOCOL = OUT / "ablasi_crop_tanpa_vektor" / "protokol_terkunci.json"
    joint_keep.PROTOCOL = OUT / "mask_utama_audio_tetap" / "protokol_terkunci.json"
    joint_more.PROTOCOL = OUT / "mask_utama_audio_tetap" / "protokol_lanjutan.json"
    uni.PROTOCOL = OUT / "protokol_terkunci.json"
    uni.FEAT_NPZ = FEATS
    uni.PLACE96 = kohort.PLACE96
    uni.TASKB_JOINT = OUT / "mask_utama_audio_tetap" / "taskB_joint.json"
    uni.JOINT_LEDGER = OUT / "mask_utama_audio_tetap" / "taskA_joint.json"
    fusi.OUT = OUT / "fusi_autoavsr"
    fusi.PROTOCOL = fusi.OUT / "protokol_terkunci.json"
    fusi.OUT.mkdir(parents=True, exist_ok=True)


def write_locks() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = {
        "locked_before_scoring": True,
        "locked_on": datetime.now().isoformat(timespec="seconds"),
        "status": "post hoc correction of the extraction; chosen after the stored-crop scores were seen",
        "change": "one Face Mesh instance per clip; crop centre, crop width and c1 from the 40-point lip set",
        "unchanged": [
            "50-folder split",
            "seeds",
            "inner-training-only CMVN",
            "architectures",
            "Equation (2)",
        ],
        "audio_arms": "not retrained; they do not read the crop",
        "gain_rule": "Equation (2): accuracy 95% fold-cluster CI above zero AND mean macro-F1 gain >= 0.05",
    }
    path = OUT / "protokol_terkunci.json"
    if not path.is_file():
        path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    gn = OUT / "groupnorm_taskA" / "protokol_terkunci.json"
    gn.parent.mkdir(parents=True, exist_ok=True)
    if not gn.is_file():
        gn.write_text(json.dumps({**lock, "stem": "GroupNorm(num_groups=2)"}, indent=2), encoding="utf-8")


def load_arrays_clean():
    acoustic, formants, _roi, _intra, lengths, speakers, labels, y, y_place = _load_arrays()
    cohort = kohort.load_clean()
    if not np.array_equal(np.asarray(speakers).astype(str), np.asarray(cohort["speakers"]).astype(str)):
        raise SystemExit("clean cohort speaker order differs from the stored archive")
    return (
        acoustic,
        formants,
        cohort["roi"],
        cohort["intra"],
        lengths,
        speakers,
        labels,
        y,
        y_place,
    )


def load_crop96_clean():
    z = np.load(kohort.PLACE96, allow_pickle=True)
    lengths = np.asarray(z["lengths"], dtype=np.int32)
    speakers = np.asarray(z["speakers"]).astype(str)
    roi = z["mouth_roi"]
    empty = np.zeros((len(lengths), int(lengths.max())), dtype=bool)
    for i, t in enumerate(lengths):
        empty[i, : int(t)] = roi[i, : int(t)].reshape(int(t), -1).max(1) == 0
    from latih_tempat_murni import pure_labels

    _sha, _letters, y_pure = pure_labels(Path(base.ARCHIVE))
    return {
        "lengths": lengths,
        "speakers": speakers,
        "roi": roi,
        "empty": empty,
        "wavlm": uni.unpack(z["wavlm_mean"], lengths, np.float32),
        "whisper": uni.unpack(z["whisper_mean"], lengths, np.float32),
        "cues": uni.unpack(z["place_cues"], lengths, np.float32),
        "intra": uni.unpack(z["intra_oral"], lengths, np.float32),
        "land": uni.unpack(z["landmarks"], lengths, np.float32),
        "y_pure": y_pure,
        "labels": np.asarray(z["labels"]).astype(str),
    }


def run(job: str, cohort: dict) -> None:
    if job == "table7":
        mask_utama.train_visual("taskA", "mouth", cohort["y_pure"], cohort, 0)
        joint_keep.train(cohort, 0)
        return
    if job == "unmasked":
        speakers = cohort["speakers"]
        unique = taska.roster(speakers)
        stamp = base.environment()
        taska.train_encoder("mouth", cohort["y_pure"], speakers, unique, stamp, 0)
        taska.train_encoder("joint", cohort["y_pure"], speakers, unique, stamp, 0)
        return
    if job == "crop_only":
        crop_only.train_arm("mouth", cohort, 0)
        crop_only.train_arm("joint", cohort, 0)
        return
    if job == "groupnorm":
        groupnorm.train_arm("mouth_masked", cohort, 0)
        groupnorm.train_arm("joint_masked", cohort, 0)
        groupnorm.train_arm("mouth_unmasked", cohort, 0)
        groupnorm.train_arm("joint_unmasked", cohort, 0)
        return
    if job == "onset":
        onset.train_arm("mouth", cohort["y_pure"], cohort, 0)
        joint_more.train_joint(
            cohort,
            cohort["y_pure"],
            joint_more.OUT / "onset_taskA_joint.json",
            "stem_only_audio_retained",
            {
                "cohort": "taskA",
                "pooling": "onset_anchored_gated_attention",
                "n_params": 80880,
                "architecture": "AudioRetainedOnsetEncoder",
            },
            AudioRetainedOnsetEncoder,
            True,
            0,
        )
        return
    if job == "oacma":
        oacma.train_arm("mouth", cohort["y_pure"], cohort, 0)
        oacma.train_arm("joint", cohort["y_pure"], cohort, 0)
        return
    if job == "taskb":
        mask_utama.train_visual("taskB", "mouth", cohort["y_route"], cohort, 0)
        joint_more.train_joint(
            cohort,
            cohort["y_route"],
            joint_more.OUT / "taskB_joint.json",
            "stem_only_audio_retained",
            {
                "cohort": "taskB",
                "n_params": 76719,
                "architecture": "AudioRetainedJointEncoder",
                "label_set": "task_b_routing",
            },
            AudioRetainedJointEncoder,
            False,
            0,
        )
        return
    if job == "fusion":
        uni.train_fusion("film", cohort, 0)
        uni.train_fusion("gated", cohort, 0)
        return
    if job == "frontend":
        if not FEATS.is_file():
            raise SystemExit("clean Auto-AVSR features are missing")
        uni.train_frontend(cohort, 0)
        fusi.ARMS = ("visual", "fusion")
        fusi.train(0)
        return
    if job == "crop96":
        if not kohort.PLACE96.is_file():
            raise SystemExit("clean 96x96 archive is missing")
        uni.load_crop96 = load_crop96_clean
        uni.train_crop96("crop96_iter1", 0)
        uni.train_crop96("crop96_iter2", 0)
        uni.train_crop96("crop96_pool", 0)
        return
    if job == "mouth3d":
        archive = kohort.write_mouth_archive()
        mouth3d_mod.VIS_ARCHIVE = archive
        taska.VIS_ARCHIVE = archive
        vis = np.load(archive, allow_pickle=True)
        stamp = base.environment()
        speakers = vis["speakers"].astype(str)
        unique = taska.roster(speakers)
        from latih_tempat_murni import pure_labels

        _sha, _letters, y_vis = pure_labels(archive)
        taska.train_mouth3d(y_vis, speakers, unique, stamp, 0)
        return
    if job == "compose":
        # Manner heads and the acoustic five-class head read no crop.
        for name in ("manner_labial", "manner_alveolar", "acoustic_five"):
            src = LOCKED_UNI / f"{name}.json"
            dst = uni.OUT / f"{name}.json"
            if not src.is_file():
                raise SystemExit(f"locked ledger missing: {src}")
            if not dst.is_file():
                shutil.copy2(src, dst)
        if not uni.TASKB_JOINT.is_file():
            raise SystemExit("Task B joint ledger is missing")
        uni.compose_five()
        return
    raise SystemExit(f"unknown job {job}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=JOBS + ("all",), default="all")
    args = parser.parse_args()
    if torch.__version__ != "2.6.0+cu124" or not torch.cuda.is_available():
        raise SystemExit("need the locked PyTorch build with CUDA")
    write_locks()
    redirect()
    inner.patch_cmvn()
    cohort = install_cohort()
    print(json.dumps({
        "empty_frames": int(cohort["empty"].sum()),
        "clips_with_empty": int(cohort["empty"].any(1).sum()),
        "job": args.job,
    }), flush=True)
    jobs = JOBS if args.job == "all" else (args.job,)
    for job in jobs:
        print("JOB", job, flush=True)
        run(job, cohort)


if __name__ == "__main__":
    main()
