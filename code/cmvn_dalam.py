"""Inner-training-only CMVN helpers for the locked 50-fold retraining.

Pass 2, which refit moments on every clip of the held-out speaker, is not
applied. Existing two-pass ledgers stay in their original folders.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(r"<PROJECT_ROOT>/P4_KingSaud")
OUT = ROOT / "hasil" / "cmvn_dalam"
PROTOCOL = OUT / "protokol_terkunci.json"


def require_protocol() -> dict:
    if not PROTOCOL.is_file():
        raise SystemExit("CMVN protocol lock is missing")
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("locked_before_scoring") is not True:
        raise SystemExit("CMVN protocol was not locked before scoring")
    if protocol.get("cmvn") != "inner_training_only":
        raise SystemExit("CMVN protocol is not inner-training-only")
    if protocol.get("pass_2_held_out_refit") is not False:
        raise SystemExit("held-out CMVN refit must stay off")
    if protocol.get("equation_2_unchanged") is not True:
        raise SystemExit("Equation (2) must stay unchanged")
    return protocol


def normalize_inner(mode, acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx):
    from loso51_place_guided_bidi_conformer_arm import cmvn_seq

    del test_idx
    if mode == "mouth":
        ac_n = acoustic
        fo_n = formants
    else:
        ac_n = cmvn_seq(acoustic.astype(np.float32), lengths, speakers, tr_idx, apply_idx)
        fo_n = cmvn_seq(formants, lengths, speakers, tr_idx, apply_idx)
    if mode == "audio":
        io_n = intra
    else:
        io_n = cmvn_seq(intra, lengths, speakers, tr_idx, apply_idx)
    return ac_n, fo_n, io_n


def skip_heldout_refit(fit_idx, apply_idx, speakers) -> bool:
    fit_idx = np.asarray(fit_idx)
    apply_idx = np.asarray(apply_idx)
    if fit_idx.size == 0 or apply_idx.size == 0:
        return False
    if not np.array_equal(np.sort(fit_idx), np.sort(apply_idx)):
        return False
    return len(np.unique(speakers[fit_idx])) == 1


def wrap_cmvn_seq(orig):
    def wrapped(arr, lengths, speakers, fit_idx, apply_idx):
        if skip_heldout_refit(fit_idx, apply_idx, speakers):
            return np.array(arr, copy=True)
        return orig(arr, lengths, speakers, fit_idx, apply_idx)

    return wrapped


def wrap_cmvn_clip_list(orig):
    def wrapped(form_clips, speakers, fit_idx, apply_idx):
        if skip_heldout_refit(fit_idx, apply_idx, speakers):
            return [arr.copy() for arr in form_clips]
        # Crop-96 Pass 1 previously applied moments only to train+val.
        # Held-out clips must receive the same inner-training moments.
        all_idx = np.arange(len(form_clips))
        return orig(form_clips, speakers, fit_idx, all_idx)

    return wrapped


def wrap_per_speaker_acoustic_cmvn(orig):
    def wrapped(x, lengths, speakers, fit_idx, apply_idx, acoustic_dim):
        if skip_heldout_refit(fit_idx, apply_idx, speakers):
            return np.array(x, copy=True)
        return orig(x, lengths, speakers, fit_idx, apply_idx, acoustic_dim)

    return wrapped


def cmvn_table_inner(sums, sumsq, lengths, speakers, inner_idx, val_idx, test_idx):
    from loso51_place96_repr_arm import stats_from

    table = {}
    for speaker in np.unique(speakers[inner_idx]):
        fit = inner_idx[speakers[inner_idx] == speaker]
        table[str(speaker)] = stats_from(sums, sumsq, lengths, fit)
    global_stats = stats_from(sums, sumsq, lengths, inner_idx)
    for speaker in np.unique(speakers[val_idx]):
        table[str(speaker)] = global_stats
    test_speaker = str(speakers[test_idx][0])
    table[test_speaker] = global_stats
    return table


def assert_inner_only_fold0() -> dict:
    import sys

    sys.path.insert(0, str(ROOT / "hasil"))
    sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")
    from latih_ablasi_seragam import SEED0, load_arrays, split_inner

    acoustic, formants, roi, intra, lengths, speakers, _labels, _y, _yp = load_arrays()
    unique = [str(s) for s in sorted(np.unique(speakers))]
    kept = [s for s in unique if s != "Terapis"]
    test_spk = kept[0]
    seed = SEED0 + unique.index(test_spk)
    test_idx = np.flatnonzero(speakers == test_spk)
    pool = np.flatnonzero((speakers != test_spk) & (speakers != "Terapis"))
    tr_idx, va_idx = split_inner(pool, speakers, 0.2, seed)
    apply_idx = np.concatenate([tr_idx, va_idx, test_idx])
    ac_n, fo_n, io_n = normalize_inner(
        "joint", acoustic, formants, intra, lengths, speakers, tr_idx, test_idx, apply_idx
    )

    def moments(arr, idx):
        block = np.concatenate([arr[i, : lengths[i]] for i in idx], axis=0)
        return float(np.max(np.abs(block.mean(0)))), float(block.std(0).min()), float(block.std(0).max())

    te_mu, te_sd_min, te_sd_max = moments(ac_n, test_idx)
    if te_mu < 0.05:
        raise SystemExit(f"held-out Whisper still looks speaker-normalized: mean abs max {te_mu}")
    two_pass_like = te_mu < 1e-4 and abs(te_sd_min - 1.0) < 1e-3 and abs(te_sd_max - 1.0) < 1e-3
    if two_pass_like:
        raise SystemExit("held-out features still match transductive speaker CMVN")
    train_speakers = [str(s) for s in np.unique(speakers[tr_idx])]
    train_mu = moments(ac_n, tr_idx[speakers[tr_idx] == train_speakers[0]])[0]
    if train_mu > 1e-4:
        raise SystemExit(f"inner-training speaker {train_speakers[0]} was not speaker-normalized: {train_mu}")
    val_spk = str(np.unique(speakers[va_idx])[0])
    val_mu = moments(ac_n, va_idx[speakers[va_idx] == val_spk])[0]
    if val_mu < 0.05:
        raise SystemExit(f"inner-validation speaker {val_spk} looks speaker-normalized: {val_mu}")
    from loso51_manner_retrain_multilayer_arm import cmvn_clip_list

    clips = [intra[i, : lengths[i]].copy() for i in range(len(lengths))]
    both = np.concatenate([tr_idx, va_idx])
    wrapped = wrap_cmvn_clip_list(cmvn_clip_list)
    fitted = wrapped(clips, speakers, tr_idx, both)
    held = wrapped(fitted, speakers, test_idx, test_idx)
    held_block = np.concatenate([held[int(i)] for i in test_idx], axis=0)
    clip_mu = float(np.max(np.abs(held_block.mean(0))))
    if clip_mu < 0.05:
        raise SystemExit(f"crop-96 held-out clips still look speaker-normalized: {clip_mu}")
    report = {
        "fold0_test_speaker": test_spk,
        "heldout_whisper_mean_abs_max": te_mu,
        "heldout_whisper_std_min": te_sd_min,
        "heldout_whisper_std_max": te_sd_max,
        "heldout_formant_mean_abs_max": moments(fo_n, test_idx)[0],
        "heldout_intra_mean_abs_max": moments(io_n, test_idx)[0],
        "train_speaker": train_speakers[0],
        "train_whisper_mean_abs_max": train_mu,
        "val_speaker": val_spk,
        "val_whisper_mean_abs_max": val_mu,
        "crop96_heldout_intra_mean_abs_max": clip_mu,
        "pass_2_applied": False,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cek_cmvn_dalam.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
