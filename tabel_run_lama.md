# Earlier runs moved out of the supplement (old numbering S23, S26, S27)

**Supplementary Table S23.** Color-stem sensitivity on the primary Task A 50-fold cohort. This table was fit under the earlier two-pass CMVN and was not retrained under inner-training-only CMVN. Its comparisons with Table 3 refer to that earlier Table 3, not to the retrained scores in the main manuscript. The protocol was locked before scoring. Source video was re-extracted with the locked crop geometry. Training reuses the stored grayscale empty-frame mask. Each setting retrains audio, mouth, and joint. The Table 3 audio arm is not the comparator. Fold macro-F1 is the mean of the stored fold scores, matching Table 3. Table 3 remains the primary test. Intervals resample the 50 folds 10,000 times. The RGB, CIELAB, and HSV audio arms are identical.

**(a)** Arm scores.

| Input | Parameters | Fold mean (%) | SD | Pooled (%) | Fold macro-F1 | Alveolar to labial |
|---|---:|---:|---:|---:|---:|---|
| RGB, CIELAB, or HSV 1×1, acoustic frames | 76,919 | 59.88 | 15.56 | 58.11 | 0.545 | 115/339 |
| RGB 1×1, mouth crop and stored vector | 76,919 | 57.07 | 17.52 | 55.16 | 0.452 | 104/339 |
| RGB 1×1, acoustic frames, crop, and stored vector | 76,919 | 65.25 | 16.20 | 64.86 | 0.586 | 82/339 |
| CIELAB 1×1, mouth crop and stored vector | 76,919 | 56.03 | 16.49 | 55.04 | 0.435 | 100/339 |
| CIELAB 1×1, acoustic frames, crop, and stored vector | 76,919 | 65.35 | 15.37 | 64.99 | 0.589 | 92/339 |
| HSV 1×1, mouth crop and stored vector | 76,919 | 54.75 | 16.69 | 53.69 | 0.438 | 99/339 |
| HSV 1×1, acoustic frames, crop, and stored vector | 76,919 | 63.83 | 15.50 | 63.64 | 0.566 | 77/339 |
| Grayscale 4×4, acoustic frames | 84,399 | 59.13 | 15.45 | 58.48 | 0.505 | 94/339 |
| Grayscale 4×4, mouth crop and stored vector | 84,399 | 53.29 | 17.56 | 52.83 | 0.421 | 114/339 |
| Grayscale 4×4, acoustic frames, crop, and stored vector | 84,399 | 66.06 | 16.20 | 65.11 | 0.576 | 82/339 |
| RGB 4×4, acoustic frames | 84,599 | 58.06 | 15.49 | 58.35 | 0.511 | 114/339 |
| RGB 4×4, mouth crop and stored vector | 84,599 | 53.24 | 16.67 | 53.81 | 0.404 | 107/339 |
| RGB 4×4, acoustic frames, crop, and stored vector | 84,599 | 62.96 | 18.13 | 62.29 | 0.545 | 70/339 |

**(b)** Paired differences. Equation (2) is scored on the joint-minus-audio rows.

| Contrast | Estimate | *d* | *p* | 95% interval | Seed |
|---|---:|---:|---:|---|---:|
| RGB 1×1 joint − audio, accuracy (points) | 5.36 | 0.35 | 0.019 | [+1.15, +9.54] | 20261289 |
| RGB 1×1 joint − audio, macro-F1 | 0.041 | 0.31 | 0.041 | [+0.004, +0.078] | 20261289 |
| CIELAB 1×1 joint − audio, accuracy (points) | 5.47 | 0.35 | 0.017 | [+1.15, +9.81] | 20261290 |
| CIELAB 1×1 joint − audio, macro-F1 | 0.044 | 0.33 | 0.025 | [+0.007, +0.081] | 20261290 |
| HSV 1×1 joint − audio, accuracy (points) | 3.95 | 0.22 | 0.065 | [−0.84, +8.61] | 20261291 |
| HSV 1×1 joint − audio, macro-F1 | 0.021 | 0.13 | 0.184 | [−0.023, +0.063] | 20261291 |
| Grayscale 4×4 joint − audio, accuracy (points) | 6.94 | 0.46 | 0.003 | [+2.87, +11.16] | 20261292 |
| Grayscale 4×4 joint − audio, macro-F1 | 0.071 | 0.55 | 0.001 | [+0.036, +0.108] | 20261292 |
| RGB 4×4 joint − audio, accuracy (points) | 4.90 | 0.39 | 0.007 | [+1.46, +8.31] | 20261293 |
| RGB 4×4 joint − audio, macro-F1 | 0.034 | 0.25 | 0.026 | [−0.004, +0.070] | 20261293 |
| RGB 1×1 joint − Table 3 joint, accuracy (points) | 1.70 | 0.10 | 0.461 | [−3.02, +6.41] | 20261294 |
| CIELAB 1×1 joint − Table 3 joint, accuracy (points) | 1.81 | 0.11 | 0.573 | [−2.57, +6.35] | 20261295 |
| HSV 1×1 joint − Table 3 joint, accuracy (points) | 0.29 | 0.02 | 0.833 | [−4.09, +4.63] | 20261296 |
| RGB 4×4 joint − grayscale 4×4 joint, accuracy (points) | −3.11 | −0.18 | 0.241 | [−8.11, +1.26] | 20261297 |
| RGB 1×1 mouth − audio, accuracy (points) | −2.81 | −0.13 | 0.298 | [−8.80, +3.06] | 20261298 |
| CIELAB 1×1 mouth − audio, accuracy (points) | −3.85 | −0.17 | 0.305 | [−10.12, +2.28] | 20261299 |
| HSV 1×1 mouth − audio, accuracy (points) | −5.13 | −0.25 | 0.129 | [−10.75, +0.17] | 20261300 |
| Grayscale 4×4 mouth − audio, accuracy (points) | −5.83 | −0.24 | 0.116 | [−12.45, +0.85] | 20261301 |
| RGB 4×4 mouth − audio, accuracy (points) | −4.82 | −0.23 | 0.122 | [−10.70, +1.01] | 20261302 |

**Supplementary Table S26.** Historical stored-crop run (shared detector); superseded by Table 3 of the main manuscript, which was retrained on the per-clip re-extraction. Rows labeled Table 3 in this table are the stored-crop scores, not the scores of the main manuscript. Post hoc lip-geometry sensitivity of Table 3 on the primary Task A 50-fold cohort (814 clips), BatchNorm2d and inner-training-only CMVN. The corrected arms take the crop center, crop width, and c₁ from the 40 Face Mesh lip indices. Everything else follows Table 3. The audio arm reads neither input and was not retrained. Table 3 remains the locked primary test. Equation (2) fails. One training seed per fold.

**(a)** Arm scores.

| Arm | Fold mean (%) | SD | Pooled (%) | Fold macro-F1 | Pooled macro-F1 [95% CI] | Alveolar to labial |
|---|---:|---:|---:|---:|---|---|
| Audio, Table 3 | 58.65 | 15.86 | 59.46 | 0.546 | 0.549 [0.503, 0.598] | 100/339 |
| Mouth, Table 3 | 50.57 | 19.28 | 52.21 | 0.425 | 0.433 [0.390, 0.480] | 103/339 |
| Mouth, corrected | 55.35 | 20.97 | 56.51 | 0.467 | 0.473 [0.427, 0.523] | 72/339 |
| Joint, Table 3 | 60.37 | 19.52 | 61.79 | 0.561 | 0.569 [0.516, 0.624] | 86/339 |
| Joint, corrected | 62.62 | 18.33 | 63.51 | 0.578 | 0.584 [0.531, 0.638] | 86/339 |

**(b)** Paired differences.

| Contrast | Estimate | *d* | *p* | 95% interval | Seed |
|---|---:|---:|---:|---|---:|
| Corrected joint − audio, accuracy (points) | +3.97 | 0.24 | 0.086 | [−0.63, +8.57] | 20261270 |
| Corrected joint − audio, macro-F1 | +0.033 | 0.20 | 0.108 | [−0.012, +0.078] | 20261270 |
| Corrected mouth − audio, accuracy (points) | −3.30 | −0.16 | 0.334 | [−8.88, +2.06] | 20261271 |
| Corrected mouth − audio, macro-F1 | −0.078 | −0.34 | 0.024 | [−0.139, −0.016] | 20261271 |
| Corrected joint − stem-free audio, accuracy (points) | +3.47 | 0.19 | 0.104 | [−1.51, +8.51] | 20261305 |
| Corrected joint − stem-free audio, macro-F1 | +0.028 | 0.14 | 0.179 | [−0.027, +0.083] | 20261305 |
| Corrected joint − Table 3 joint, accuracy (points) | +2.25 | 0.16 | 0.480 | [−1.25, +6.40] | 20261303 |
| Corrected joint − Table 3 joint, macro-F1 | +0.018 | 0.13 | 0.439 | [−0.017, +0.059] | 20261303 |
| Corrected mouth − Table 3 mouth, accuracy (points) | +4.78 | 0.30 | 0.082 | [+0.48, +9.29] | 20261304 |
| Corrected mouth − Table 3 mouth, macro-F1 | +0.042 | 0.24 | 0.151 | [−0.005, +0.091] | 20261304 |

**Supplementary Table S27.** Historical stored-crop run (shared detector); superseded by Supplementary Table S9, which was retrained on the per-clip re-extraction. Rows labeled Table 3 or stored in this table are the stored-crop scores, not the scores of the main manuscript. Post hoc lip-geometry sensitivity of the Auto-AVSR results on the primary Task A 50-fold cohort (814 clips). The frozen frontend reads crops centered and sized with the 40 Face Mesh lip indices. Frontend weights, head, fusion architecture, splits, seeds, empty-frame mask, inner-training-only CMVN, and Equation (2) are unchanged. The audio arms read no crop and were not retrained. One training seed per fold. Intervals are 95% fold-cluster bootstrap (10,000 resamples, seed 20261306), so intervals for stored contrasts can differ in the second decimal from Supplementary Table S9.

**(a)** Arm scores.

| Arm | Fold mean (%) | SD | Fold macro-F1 | Balanced accuracy | Pooled macro-F1 | Alveolar to labial |
|---|---:|---:|---:|---:|---:|---|
| Audio, same architecture | 56.83 | 13.41 | 0.531 | 0.588 | 0.537 | 107/339 |
| Frontend head, stored crop | 63.80 | 16.98 | 0.571 | 0.614 | 0.556 | 88/339 |
| Frontend head, corrected crop | 64.06 | 17.70 | 0.576 | 0.624 | 0.582 | 76/339 |
| Visual, stored crop | 60.48 | 20.43 | 0.559 | 0.608 | 0.534 | 78/339 |
| Visual, corrected crop | 59.22 | 17.50 | 0.533 | 0.591 | 0.526 | 84/339 |
| Fusion, stored crop | 67.26 | 17.17 | 0.623 | 0.674 | 0.627 | 95/339 |
| Fusion, corrected crop | 66.17 | 19.90 | 0.621 | 0.686 | 0.630 | 87/339 |
| Probability average, stored crop | 70.13 | 19.25 | 0.655 | 0.692 | 0.649 | 69/339 |
| Probability average, corrected crop | 69.42 | 17.54 | 0.654 | 0.693 | 0.653 | 74/339 |
| Small-stem joint, Table 3 | 60.37 | 19.52 | 0.561 | 0.621 | 0.569 | 86/339 |
| Small-stem joint, corrected | 62.62 | 18.33 | 0.578 | 0.635 | 0.584 | 86/339 |

**(b)** Paired differences.

| Contrast | Accuracy (points) [95% CI] | *p* | Macro-F1 [95% CI] | Equation (2) |
|---|---|---:|---|---|
| Corrected fusion − audio | +9.34 [+4.34, +14.34] | 0.001 | +0.090 [+0.029, +0.149] | Pass |
| Corrected fusion − corrected visual | +6.94 [+3.16, +11.05] | <0.001 | +0.088 [+0.044, +0.134] | Pass |
| Corrected visual − audio | +2.39 [−2.57, +7.39] | 0.352 | +0.002 [−0.060, +0.065] | Fail |
| Corrected fusion − Table 3 audio | +7.52 [+1.69, +13.36] | 0.013 | +0.075 [+0.007, +0.140] | Pass |
| Corrected fusion − Table 3 joint | +5.79 [+0.48, +11.08] | 0.039 | +0.060 [−0.006, +0.123] | Pass |
| Corrected fusion − corrected joint | +3.54 [−1.76, +8.84] | 0.156 | +0.042 [−0.020, +0.103] | Fail |
| Corrected fusion − corrected head | +2.10 [−2.20, +6.39] | 0.340 | +0.045 [−0.007, +0.097] | Fail |
| Corrected head − Table 3 audio | +5.41 [+0.16, +10.50] | 0.017 | +0.030 [−0.028, +0.086] | Fail |
| Corrected average − Table 3 audio | +10.78 [+7.34, +14.38] | <0.001 | +0.108 [+0.071, +0.146] | Pass |
| Corrected fusion − stem-free audio, seed 1 | +7.01 [+1.47, +12.54] | 0.016 | +0.070 [+0.008, +0.131] | Pass |
| Corrected fusion − stem-free audio, seed 2 | +6.42 [+0.97, +12.02] | 0.032 | +0.055 [−0.008, +0.117] | Pass |
| Corrected fusion − stem-free audio, seed 3 | +7.08 [+2.61, +11.62] | 0.005 | +0.061 [+0.004, +0.115] | Pass |
| Head, corrected − stored | +0.26 [−2.82, +3.18] | 0.752 | +0.005 [−0.030, +0.041] | — |
| Visual, corrected − stored | −1.26 [−5.10, +2.51] | 0.533 | −0.027 [−0.068, +0.014] | — |
| Fusion, corrected − stored | −1.10 [−4.00, +1.70] | 0.617 | −0.002 [−0.041, +0.036] | — |
| Average, corrected − stored | −0.71 [−3.06, +1.51] | 0.753 | −0.002 [−0.028, +0.025] | — |


## Seeds of superseded or moved analyses

| Seed | Contrast |
|---|---|
| 20261238 | Earlier two-pass Task A crop contrast; superseded by seed 20261270 |
| 20261242 | Earlier two-pass FiLM minus audio; superseded by seed 20261279 |
| 20261243 | Earlier two-pass gated mix minus audio; superseded by seed 20261280 |
| 20261244 | Earlier two-pass 96×96 iteration 1 interval; superseded by seed 20261283 |
| 20261245 | Earlier two-pass 96×96 iteration 2 interval; superseded by seed 20261284 |
| 20261246 | Earlier two-pass 96×96 layer pooling interval; superseded by seed 20261285 |
| 20261247 | Earlier two-pass frozen frontend interval; superseded by seed 20261282 |
| 20261250 | Earlier two-pass crop-only joint minus audio; superseded by seed 20261272 |
| 20261251 | Earlier two-pass Table 3 joint minus crop-only joint; superseded by seed 20261273 |
| 20261252 | Earlier two-pass Table 3 mouth minus crop-only mouth; superseded by seed 20261274 |
| 20261255 | Earlier pooled macro-F1 intervals, superseded on the retrained primary cohort by seed 20261288 |
| 20261256 | Earlier two-pass GroupNorm masked joint minus unmasked joint; superseded by seed 20261276 |
| 20261257 | Earlier two-pass GroupNorm masked joint minus audio; superseded by seed 20261275 |
| 20261258 | Earlier two-pass GroupNorm unmasked joint minus audio; superseded by seed 20261291 |
| 20261259 | Earlier two-pass GroupNorm masked mouth minus unmasked mouth; superseded by seed 20261292 |
| 20261289 | RGB 1×1 joint minus the RGB 1×1 audio arm (Supplementary Table S23) |
| 20261290 | CIELAB 1×1 joint minus the CIELAB 1×1 audio arm (Supplementary Table S23) |
| 20261291 | HSV 1×1 joint minus the HSV 1×1 audio arm (Supplementary Table S23) |
| 20261292 | Grayscale 4×4 joint minus the grayscale 4×4 audio arm (Supplementary Table S23) |
| 20261293 | RGB 4×4 joint minus the RGB 4×4 audio arm (Supplementary Table S23) |
| 20261294 | RGB 1×1 joint minus the Table 3 joint arm (Supplementary Table S23) |
| 20261295 | CIELAB 1×1 joint minus the Table 3 joint arm (Supplementary Table S23) |
| 20261296 | HSV 1×1 joint minus the Table 3 joint arm (Supplementary Table S23) |
| 20261297 | RGB 4×4 joint minus the grayscale 4×4 joint arm (Supplementary Table S23) |
| 20261298 | RGB 1×1 mouth minus the RGB 1×1 audio arm (Supplementary Table S23) |
| 20261299 | CIELAB 1×1 mouth minus the CIELAB 1×1 audio arm (Supplementary Table S23) |
| 20261300 | HSV 1×1 mouth minus the HSV 1×1 audio arm (Supplementary Table S23) |
| 20261301 | Grayscale 4×4 mouth minus the grayscale 4×4 audio arm (Supplementary Table S23) |
| 20261302 | RGB 4×4 mouth minus the RGB 4×4 audio arm (Supplementary Table S23) |
| 20261303 | Corrected-lip-geometry joint arm minus the Table 3 joint arm (Supplementary Table S26) |
| 20261304 | Corrected-lip-geometry mouth arm minus the Table 3 mouth arm (Supplementary Table S26) |
| 20261305 | Corrected-lip-geometry joint arm minus the stem-free audio control (Supplementary Table S26) |
| 20261306 | Corrected-crop Auto-AVSR contrasts (Supplementary Table S27) |
