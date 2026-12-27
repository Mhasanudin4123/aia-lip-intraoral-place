"""Training cohort whose visual inputs come from the per-clip re-extraction.

The stored archive is left untouched. Crop pixels, the lip ratio, and the three
colour proxies are replaced by the re-extraction that opens one Face Mesh
instance per clip. The crop centre, crop width, and c1 use the full 40-point
lip set. The empty-frame mask is recomputed from the new crops.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")

import latih_mask_empty as mask_empty  # noqa: E402
from latih_mask_empty import load_cohort as load_stored  # noqa: E402

# The stored loader still asserts the old empty-frame counts. Those counts
# describe the shared-detector archive, which this loader replaces.
STORED_EMPTY_FRAMES = 691
STORED_EMPTY_CLIPS = 585

ARCHIVE = HERE / "arsip_bersih.npz"
PLACE96 = HERE / "place96_bersih.npz"
MOUTH = HERE / "mouth_bersih.npz"


def load_clean() -> dict:
    previous = (mask_empty.EXPECTED_EMPTY_FRAMES, mask_empty.EXPECTED_EMPTY_CLIPS)
    mask_empty.EXPECTED_EMPTY_FRAMES = STORED_EMPTY_FRAMES
    mask_empty.EXPECTED_EMPTY_CLIPS = STORED_EMPTY_CLIPS
    try:
        cohort = load_stored()
    finally:
        mask_empty.EXPECTED_EMPTY_FRAMES, mask_empty.EXPECTED_EMPTY_CLIPS = previous
    z = np.load(ARCHIVE)
    if not np.array_equal(z["lengths"].astype(int), cohort["lengths"].astype(int)):
        raise SystemExit("clip order differs from the training archive")
    t = cohort["roi"].shape[1]
    intra = np.asarray(z["intra_oral"][:, :t], dtype=np.float32).copy()
    intra[:, :, 0] = z["ratio40"][:, :t]
    roi = np.asarray(z["roi40"][:, :t])
    n = len(roi)
    empty = np.zeros_like(cohort["empty"])
    empty[:, :t] = roi.reshape(n, t, -1).max(2) == 0
    inside = np.arange(cohort["empty"].shape[1])[None] < cohort["lengths"][:, None]
    if any(bool(empty[i, : cohort["lengths"][i]].all()) for i in range(n)):
        raise SystemExit("a clip is empty on every frame; masking would drop it")
    cohort["roi"], cohort["intra"], cohort["empty"] = roi, intra, empty & inside
    return cohort


def write_mouth_archive() -> Path:
    """Archive in the stored mouth-ROI layout, with the corrected visual arrays."""
    if MOUTH.is_file():
        return MOUTH
    src = np.load(r"<PROJECT_ROOT>/P1_Inass\p0_output\features_mouth_roi_intraoral_50hz_loso51.npz", allow_pickle=True)
    z = np.load(ARCHIVE)
    if not np.array_equal(src["sha256"].astype(str), z["sha256"].astype(str)):
        raise SystemExit("clean archive clip order differs from the stored mouth archive")
    intra = np.asarray(z["intra_oral"], dtype=np.float32).copy()
    intra[:, :, 0] = z["ratio40"]
    payload = {k: src[k] for k in src.files}
    payload["mouth_roi"] = z["roi40"]
    payload["intra_oral"] = intra
    np.savez_compressed(MOUTH, **payload)
    return MOUTH
