"""Re-extract both crop geometries with one Face Mesh instance per clip.

The only change from the stored pipeline is the per-clip detector reset. The
window, alignment, crop rules, hold-last-detection rule and 50 Hz resampling are
those of build_mouth_roi_intraoral_50hz.py and ekstrak_geometri_penuh.py, whose
crop functions are imported. Detection flags per source frame are stored.
Run with the MediaPipe 0.10.14 interpreter. Output stays local.
"""
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, r"<PROJECT_ROOT>/P1_Inass\Scripts")
from build_mouth_roi_intraoral_50hz import active_window_sec, align_and_crop_mouth, resolve_path  # noqa: E402
from ekstrak_geometri_penuh import crop_and_ratio  # noqa: E402

ARCHIVE = Path(r"<PROJECT_ROOT>/P1_Inass\p0_output\features_mouth_roi_intraoral_50hz_loso51.npz")


def to50_roi(frames, target):
    x = torch.from_numpy(np.stack(frames)).float()[None, None]
    y = F.interpolate(x, size=(target, 64, 64), mode="trilinear", align_corners=False)[0, 0]
    return y.clamp(0, 255).byte().numpy()


def to50_vec(values, target):
    x = torch.from_numpy(np.asarray(values, np.float32).reshape(len(values), -1)).T[None]
    return F.interpolate(x, size=target, mode="linear", align_corners=False)[0].T.numpy()


def extract(path, target, mesh):
    start, end = active_window_sec(path)
    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cur = int(start * fps)
    final = max(cur + 1, int(end * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, cur)
    blank = np.zeros((64, 64), np.uint8)
    roi, intra, roi40, ratio40 = blank, np.zeros(4, np.float32), blank, 0.0
    rois, intras, rois40, ratios40, flags = [], [], [], [], []
    while cap.isOpened() and cur <= final:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        res = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        found = res.multi_face_landmarks is not None
        if found:
            lm = res.multi_face_landmarks[0].landmark
            roi, intra = align_and_crop_mouth(frame, lm, w, h)
            roi40, ratio40 = crop_and_ratio(frame, lm, w, h)
        rois.append(roi)
        intras.append(intra)
        rois40.append(roi40)
        ratios40.append(ratio40)
        flags.append("1" if found else "0")
        cur += 1
    cap.release()
    if not rois:
        raise RuntimeError("no frame decoded")
    return (to50_roi(rois, target), to50_vec(intras, target),
            to50_roi(rois40, target), to50_vec(ratios40, target)[:, 0], "".join(flags))


def main():
    z = np.load(ARCHIVE, allow_pickle=True)
    lengths, paths, stored = z["lengths"].astype(int), z["paths"], z["mouth_roi"]
    n, tmax = stored.shape[:2]
    roi, roi40 = np.zeros_like(stored), np.zeros_like(stored)
    intra = np.zeros((n, tmax, 4), np.float32)
    ratio40 = np.zeros((n, tmax), np.float32)
    flags = []
    for i, t in enumerate(lengths):
        mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, max_num_faces=1, refine_landmarks=True,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        )
        roi[i, :t], intra[i, :t], roi40[i, :t], ratio40[i, :t], f = extract(resolve_path(paths[i]), int(t), mesh)
        mesh.close()
        flags.append(f)
        if i % 100 == 0:
            print("clip", i, flush=True)
    np.savez_compressed(HERE / "arsip_bersih.npz", mouth_roi=roi, intra_oral=intra, roi40=roi40,
                        ratio40=ratio40, flags=np.asarray(flags), lengths=lengths, sha256=z["sha256"])
    inside = np.arange(tmax)[None] < lengths[:, None]
    empty = lambda a: (a.reshape(n, tmax, -1).max(2) == 0) & inside
    same = (roi == stored).reshape(n, tmax, -1)
    later = inside.copy()
    later[:, :3] = False
    report = {
        "clips": n,
        "source_frames": sum(map(len, flags)),
        "source_frames_missed": sum(f.count("0") for f in flags),
        "clips_missing_source_frame0": sum(f[0] == "0" for f in flags),
        "empty_frames_50hz_stored": int(empty(stored).sum()),
        "empty_frames_50hz_new": int(empty(roi).sum()),
        "clips_with_empty_new": int(empty(roi).any(1).sum()),
        "empty_frames_50hz_new_40pt": int(empty(roi40).sum()),
        "pixel_identity_from_frame3": float(same[later].mean()),
    }
    (HERE / "ekstraksi.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
