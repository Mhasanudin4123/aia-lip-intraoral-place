"""Retrain the primary 50-fold cohort under inner-training-only CMVN.

Locked in hasil/cmvn_dalam/protokol_terkunci.json before any fold is scored.
Two-pass ledgers in the original hasil folders are not overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import cmvn_dalam as lock
import latih_50fold_tanpa_terapis as taskb_audio
import latih_50fold_taskA as taska
import latih_ablasi_crop_tanpa_vektor as crop_only
import latih_ablasi_seragam as base
import latih_groupnorm_taskA as groupnorm
import latih_joint_audio_tetap as joint_keep
import latih_joint_audio_tetap_lanjutan as joint_keep_more
import latih_mask_utama as mask_utama
import latih_oacma as oacma
import latih_onset_pool as onset
import latih_unifikasi_50fold as unifikasi
from latih_joint_audio_tetap import AudioRetainedJointEncoder
from latih_joint_audio_tetap_lanjutan import AudioRetainedOnsetEncoder
from latih_mask_empty import load_cohort

ROOT = base.ROOT
OUT = lock.OUT
REQUIRED_TORCH = "2.6.0+cu124"
JOBS = (
    "table7",
    "unmasked",
    "crop_only",
    "groupnorm",
    "onset",
    "oacma",
    "fusion",
    "taskb",
    "frontend",
    "crop96",
    "acoustic",
    "manner",
    "compose",
)


def patch_cmvn() -> None:
    import loso51_frame_whisper_arm as fa

    base.normalize = lock.normalize_inner
    base.cmvn_seq = lock.wrap_cmvn_seq(base.cmvn_seq)
    unifikasi.frontend_cmvn = lock.wrap_cmvn_seq(unifikasi.frontend_cmvn)
    unifikasi.cmvn_clip_list = lock.wrap_cmvn_clip_list(unifikasi.cmvn_clip_list)
    unifikasi.cmvn_table = lock.cmvn_table_inner
    fa.per_speaker_acoustic_cmvn = lock.wrap_per_speaker_acoustic_cmvn(fa.per_speaker_acoustic_cmvn)


def redirect() -> None:
    mapping = {
        taska: OUT / "taskA_50",
        mask_utama: OUT / "mask_utama",
        joint_keep: OUT / "mask_utama_audio_tetap",
        joint_keep_more: OUT / "mask_utama_audio_tetap",
        groupnorm: OUT / "groupnorm_taskA",
        crop_only: OUT / "ablasi_crop_tanpa_vektor",
        onset: OUT / "onset_pool",
        oacma: OUT / "oacma",
        unifikasi: OUT / "unifikasi_50",
        taskb_audio: OUT / "ablasi_tanpa_terapis",
    }
    for module, path in mapping.items():
        path.mkdir(parents=True, exist_ok=True)
        module.OUT = path
    groupnorm.PROTOCOL = OUT / "protokol_terkunci.json"
    crop_only.PROTOCOL = OUT / "protokol_crop_only.json"
    crop_only.AUDIO_LEDGER = OUT / "taskA_50" / "encoder_audio.json"
    crop_only.MOUTH_LEDGER = OUT / "mask_utama" / "taskA_mouth.json"
    crop_only.JOINT_LEDGER = OUT / "mask_utama_audio_tetap" / "taskA_joint.json"
    joint_keep.PROTOCOL = OUT / "protokol_terkunci.json"
    joint_keep.AUDIO_LEDGER = OUT / "taskA_50" / "encoder_audio.json"
    joint_keep.MOUTH_LEDGER = OUT / "mask_utama" / "taskA_mouth.json"
    unifikasi.PROTOCOL = OUT / "protokol_terkunci.json"
    unifikasi.AUDIO_LEDGER = OUT / "taskA_50" / "encoder_audio.json"
    unifikasi.JOINT_LEDGER = OUT / "mask_utama_audio_tetap" / "taskA_joint.json"
    unifikasi.TASKB_JOINT = OUT / "mask_utama_audio_tetap" / "taskB_joint.json"
    joint_keep_more.PROTOCOL = OUT / "protokol_lanjutan.json"
    mask_utama.AUDIO_LEDGER = {
        "taskA": OUT / "taskA_50" / "encoder_audio.json",
        "taskB": OUT / "ablasi_tanpa_terapis" / "audio.json",
    }


def write_aux_locks() -> None:
    crop_lock = {
        "locked_before_scoring": True,
        "table_7_remains_primary": True,
        "equation_2_unchanged": True,
        "bootstrap_seeds": {
            "20261250": "crop-only joint (V, 0, A) minus the Table 7 audio arm",
            "20261251": "Table 7 joint (V, C, A) minus crop-only joint (V, 0, A)",
            "20261252": "Table 7 mouth (V, C, 0) minus crop-only mouth (V, 0, 0)",
            "20261253": "crop-only mouth (V, 0, 0) minus the Table 7 audio arm",
            "20261254": "crop-only joint (V, 0, A) minus crop-only mouth (V, 0, 0)",
        },
        "cmvn": "inner_training_only",
    }
    (OUT / "protokol_crop_only.json").write_text(json.dumps(crop_lock, indent=2), encoding="utf-8")
    lanjutan = {
        "locked_before_scoring": True,
        "cmvn": "inner_training_only",
        "equation_2_unchanged": True,
        "shared_joint_rule": "An all-zero crop leaves the visual stem. The acoustic state at that frame stays. The temporal mask is the stored clip length, matching the audio arm.",
    }
    (OUT / "mask_utama_audio_tetap" / "protokol_lanjutan.json").write_text(
        json.dumps(lanjutan, indent=2), encoding="utf-8"
    )


def run_job(job: str, max_folds: int) -> None:
    cohort = load_cohort()
    stamp = base.environment()
    archive_speakers = cohort["speakers"]
    unique = taska.roster(archive_speakers)
    if job == "table7":
        taska.train_encoder("audio", cohort["y_pure"], archive_speakers, unique, stamp, max_folds)
        mask_utama.train_visual("taskA", "mouth", cohort["y_pure"], cohort, max_folds)
        joint_keep.train(cohort, max_folds)
        return
    if job == "unmasked":
        taska.train_encoder("mouth", cohort["y_pure"], archive_speakers, unique, stamp, max_folds)
        taska.train_encoder("joint", cohort["y_pure"], archive_speakers, unique, stamp, max_folds)
        return
    if job == "crop_only":
        crop_only.train_arm("mouth", cohort, max_folds)
        crop_only.train_arm("joint", cohort, max_folds)
        return
    if job == "groupnorm":
        for arm in groupnorm.ARMS:
            groupnorm.train_arm(arm, cohort, max_folds)
        return
    if job == "onset":
        onset.train_arm("audio", cohort["y_pure"], cohort, max_folds)
        onset.train_arm("mouth", cohort["y_pure"], cohort, max_folds)
        joint_keep_more.train_joint(
            cohort,
            cohort["y_pure"],
            joint_keep_more.OUT / "onset_taskA_joint.json",
            "stem_only_audio_retained",
            {
                "cohort": "taskA",
                "pooling": "onset_anchored_gated_attention",
                "n_params": 80880,
                "architecture": "AudioRetainedOnsetEncoder",
            },
            AudioRetainedOnsetEncoder,
            True,
            max_folds,
        )
        return
    if job == "oacma":
        for mode in oacma.MODES:
            oacma.train_arm(mode, cohort["y_pure"], cohort, max_folds)
        return
    if job == "fusion":
        unifikasi.train_fusion("film", cohort, max_folds)
        unifikasi.train_fusion("gated", cohort, max_folds)
        return
    if job == "taskb":
        unique_b, _n = taskb_audio.roster(archive_speakers)
        audit = {"note": "inner-training-only CMVN Task B audio"}
        taskb_audio.train_mode("audio", max_folds, stamp, audit, unique_b)
        mask_utama.train_visual("taskB", "mouth", cohort["y_route"], cohort, max_folds)
        joint_keep_more.train_joint(
            cohort,
            cohort["y_route"],
            joint_keep_more.OUT / "taskB_joint.json",
            "stem_only_audio_retained",
            {
                "cohort": "taskB",
                "n_params": 76719,
                "architecture": "AudioRetainedJointEncoder",
                "label_set": "task_b_routing",
            },
            AudioRetainedJointEncoder,
            False,
            max_folds,
        )
        return
    if job == "frontend":
        unifikasi.train_frontend(cohort, max_folds)
        return
    if job == "crop96":
        unifikasi.train_crop96("crop96_iter1", max_folds)
        unifikasi.train_crop96("crop96_iter2", max_folds)
        unifikasi.train_crop96("crop96_pool", max_folds)
        return
    if job == "acoustic":
        unifikasi.train_acoustic(cohort, max_folds)
        return
    if job == "manner":
        unifikasi.train_manner(max_folds)
        return
    if job == "compose":
        unifikasi.compose_five()
        return
    raise SystemExit(f"unknown job {job}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", choices=JOBS + ("all", "check"), default="all")
    parser.add_argument("--max-folds", type=int, default=0)
    args = parser.parse_args()
    protocol = lock.require_protocol()
    print(json.dumps({"protocol": protocol["cmvn"], "locked_on": protocol["locked_on"]}), flush=True)
    report = lock.assert_inner_only_fold0()
    print(json.dumps(report, indent=2), flush=True)
    if args.job == "check":
        return
    import torch

    if torch.__version__ != REQUIRED_TORCH:
        raise SystemExit(f"need {REQUIRED_TORCH}, found {torch.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    exe = Path(sys.executable).resolve()
    if "VE_KingSaud" not in str(exe):
        raise SystemExit(f"need VE_KingSaud interpreter, found {exe}")
    patch_cmvn()
    redirect()
    write_aux_locks()
    jobs = JOBS if args.job == "all" else (args.job,)
    for job in jobs:
        print(f"=== job {job} ===", flush=True)
        run_job(job, args.max_folds)


if __name__ == "__main__":
    main()
