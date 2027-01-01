# De-identified ledgers and code: visual place-of-articulation cues

Companion files for the unpublished manuscript "Does Lip Video Add Place-of-Articulation Information to Audio in Children's Speech-Therapy Recordings? A Single-Centre Robustness Analysis".

## Contents

- `ledgers/`: per-fold reference labels and predictions (`fold`, `seed`, `y_true`, `y_pred` or `proba`). Place classes are 0 = labial, 1 = alveolar, 2 = labiodental.
- `code/`: training and scoring scripts as run, with local paths replaced by `<PROJECT_ROOT>` and one private folder mapping removed. The scripts import data loaders and model classes from a private companion project and need the restricted recordings, so **they document the procedure but do not run on their own**. Table numbers in the comments of the older scripts follow earlier drafts.

| Ledger name | Analysis |
|---|---|
| `table3_*` | Primary matched ablation, 50 folds |
| `unmasked_*`, `crop_only_*`, `groupnorm_*`, `onset_*`, `crossattn_*`, `stemfree_audio_*` | Sensitivity analyses |
| `film`, `gated` | Conditional fusion operators |
| `mouth3d`, `crop96_*`, `frontend_head`, `fusion_*` | Higher-capacity visual variants and pretrained fusion |
| `child42_*` | One fold per child group (42 groups) |
| `lima_seed_*` | Table 2 arms with four further training seeds |
| `akustik_*` | Stronger acoustic baseline (Whisper-Tiny, WavLM layer mean, formants) |

`tabel_run_lama.md` keeps tables of earlier runs that were moved out of the supplement.

No video, audio, face image, speaker identifier, folder name, or source file name is included. A speaker fold is not the same as a child, so only the `child42_*` and `factorial_anak42_*` ledgers use child-grouped folds, and that grouping is unverified.

## Factorial analysis (Supplementary Table S29)

`ledgers/factorial_{split}_{arm}_s{seed}.json` hold the 50 ledgers of the split x stem normalization x audio control analysis; `code/latih_faktorial.py` is the training script and `python code/nilai_faktorial.py` recomputes the table from the ledgers (numpy and scipy only). `ledgers/factorial_protokol_terkunci.json`, `ledgers/factorial_amandemen_reproduksi.txt`, and `ledgers/factorial_cek_reproduksi.json` record the design written before the run and the reproduction checks. The analysis is post hoc.

## Symmetric feature normalization (Supplementary Table S33)

`ledgers/symmetric_{arm}_s{seed}.json` hold the 50 ledgers of each arm (joint, audio, stem-free audio; five seeds); `code/latih_simetris.py` is the training script, `ledgers/symmetric_protokol_terkunci.json` the protocol written before training, and `python code/nilai_simetris.py` recomputes panel (a) from the ledgers (numpy only). The analysis is post hoc.

## Files that correspond to the current supplement

These earlier ledgers all use the clips of the 895-clip archive with the first video extraction.

| File | Supplementary table |
|---|---|
| `ledgers/frozen_frontend_folds.json`, `ledgers/frozen_frontend_summary.json` | not in the current supplement |
| `ledgers/onset_contrasts.json`, `ledgers/onset_vectors.csv` | S9 and S10 (`onset_vectors.csv` carries pair-folder labels only) |
| `ledgers/threshold_lock.json` | S11 |
| `ledgers/empty_crop_illumination.json` | S12, panels (a) and (b) |
| `ledgers/empty_mask_purified_audio.json`, `..._mouth.json`, `..._joint.json`, `ledgers/empty_mask_summary.json` | not in the current supplement |

## Earlier analyses that the current manuscript does not report

The remaining ledgers belong to earlier analyses. Most of them store the five pair-folder labels, and many recordings are filed in more than one pair folder, so these labels are not a reliable target. Their scores must not be compared with the manuscript.

- `matched_encoder_*`, `therapist_excluded_*`
- `film_fusion`, `gated_fusion`, `conditional_fusion_summary`, `gated_retrain_*`
- `empty_mask_routing_*`
- `acoustic_five_*`, `mouth_only_place_summary`, `mouth_fusion_five_way_summary`
- `place_then_manner_summary`, `oracle_manner_blend_summary`, `place_primary_endpoints`
- `place96_iteration1_summary`, `place96_iteration2_summary`, `place96_layer_pooling_summary`
- `rater_sheet_audit` (discarded rating sheets; not a label audit)
- `cohort_summary`, `mouth_archive_status`

The files in `figures/` belong to an earlier version of the manuscript.

## Ethics

Identifiable recordings remain in hospital custody. The study was approved by the ethics committee of Dr. Soeharto Heerdjan Mental Hospital, Jakarta (No. PP.06.02/D.XXXVIII/2834/2025, 25 March 2025, valid until 25 March 2026). An application to extend the approval is in progress. An earlier version of this repository gave an incorrect approval number.

## License

Ledgers and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
