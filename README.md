# De-identified ledgers for visual place-of-articulation cues

Public companion to the manuscript “Evaluating Visual Place-of-Articulation Cues in Pediatric Clinical Audiovisual Recordings: A Speaker-Disjoint Ablation Study,” prepared for the *Journal of King Saud University – Computer and Information Sciences*.

These files are fold-level predictions and summary scores for 895 clips and 51 speaker folds. They contain no video, no mouth-crop pixels, no speaker identifiers, and no source file names. Folder names were removed. Fold order is the alphabetical roster used by the 51-fold protocol.

Identifiable recordings remain in hospital custody under an institutional ethics approval and are not in this repository. The feature archive is not released.

## What each file supports

| File | Manuscript use |
|---|---|
| `ledgers/matched_encoder_audio.json` | Table 8, acoustic arm. Fold labels and probabilities |
| `ledgers/matched_encoder_mouth.json` | Table 8, mouth arm |
| `ledgers/matched_encoder_joint.json` | Table 8, joint arm |
| `ledgers/matched_encoder_summary.json` | Table 8 paired contrasts |
| `ledgers/therapist_excluded_audio.json` | Supplementary Table S3, acoustic arm |
| `ledgers/therapist_excluded_mouth.json` | Supplementary Table S3, mouth arm |
| `ledgers/therapist_excluded_joint.json` | Supplementary Table S3, joint arm |
| `ledgers/therapist_excluded_summary.json` | Supplementary Table S3 paired contrasts |
| `ledgers/film_fusion.json` | Table 10, FiLM arm |
| `ledgers/gated_fusion.json` | Table 10, gated arm |
| `ledgers/conditional_fusion_summary.json` | Table 10 paired contrasts |
| `ledgers/gated_retrain_clean50.json` | Supplementary Table S9, clean 50-fold gated mix. Fold predictions and held-out gate sums |
| `ledgers/gated_retrain_masked.json` | Supplementary Table S9, empty-frame-masked gated mix. Fold predictions and held-out gate sums |
| `ledgers/gated_retrain_summary.json` | Supplementary Table S9 paired contrasts and gate statistics |
| `ledgers/empty_mask_routing_audio.json` | Supplementary Table S7(d), acoustic arm |
| `ledgers/empty_mask_routing_mouth.json` | Supplementary Table S7(d), mouth arm |
| `ledgers/empty_mask_routing_joint.json` | Supplementary Table S7(d), joint arm |
| `ledgers/empty_mask_purified_audio.json` | Supplementary Table S7(e), acoustic arm |
| `ledgers/empty_mask_purified_mouth.json` | Supplementary Table S7(e), mouth arm |
| `ledgers/empty_mask_purified_joint.json` | Supplementary Table S7(e), joint arm |
| `ledgers/empty_mask_summary.json` | Supplementary Table S7(f) paired contrasts |
| `ledgers/empty_crop_illumination.json` | Supplementary Table S7(a)–(c) |
| `ledgers/acoustic_five_folds.json` | Section 5.4 acoustic five-class head, fold predictions |
| `ledgers/acoustic_five_summary.json` | Section 5.4 aggregate scores |
| `ledgers/frozen_frontend_folds.json` | Section 5.5 and Supplementary Table S6, fold predictions |
| `ledgers/frozen_frontend_summary.json` | Supplementary Table S6 aggregate scores |
| `ledgers/onset_vectors.csv` | Onset means at 0–80 ms, one row per clip, fold index only |
| `ledgers/onset_contrasts.json` | Supplementary Tables S1 and S8 |
| `ledgers/threshold_lock.json` | Supplementary Table S5 |
| `ledgers/cohort_summary.json` | Table 4 cohort fields, without folder names |
| `ledgers/place_primary_endpoints.json` | Supplementary Tables S2 and S4 |
| `ledgers/rater_sheet_audit.json` | Discarded 100-clip sheets. Both raters copied the stored label |
| `ledgers/mouth_only_place_summary.json` | Mouth-only place. Pooled accuracy is 50.17% |
| `ledgers/mouth_fusion_five_way_summary.json` | Mouth fused with audio. Speaker-equal accuracy is 56.97% |
| `ledgers/place_then_manner_summary.json` | Composed five-way accuracy and the locked true-place ceiling |
| `ledgers/place96_iteration1_summary.json` | Figure 3 count matrix and the first 96×96 row |
| `ledgers/place96_iteration2_summary.json` | Second 96×96 training |
| `ledgers/place96_layer_pooling_summary.json` | Layer-pooling 96×96 training |
| `ledgers/oracle_manner_blend_summary.json` | Withheld manner blend. Not an endpoint, and not used to choose the place-encoder hyperparameters |
| `ledgers/mouth_archive_status.json` | Crop size, frame rate, and clip count of the withheld feature archive |
| `figures/` | The three manuscript figures in PNG and draw.io |

## License

The ledgers and figures in this repository are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
