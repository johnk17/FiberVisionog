# Combined V2 dataset and evaluation

The verified Combined V2 archive contains **3,192 images** across the three official splits. The count excludes the auxiliary baseline-only subset because it is outside Combined V2 train, validation and independent test. A clean image has an empty detection label. The same image can contain multiple defects.

| Source | Training | Validation | Independent test |
|---|---:|---:|---:|
| FabriD V5 (Sabbir Ahmed and coauthors) | 2,093 | 560 | 485 |
| Fabric Anomaly Recognition (Md Amir Hamza and coauthors) | 32 | 0 | 0 |
| BDFD9 v3 (Prious Chandra Nath and coauthors) | 15 | 0 | 0 |
| TSFabrics (Yan-Qin Ni and coauthors) | 7 | 0 | 0 |
| **All images** | **2,147** | **560** | **485** |
| Clean images | 536 | 147 | 110 |

The archive identifies 44 training capture groups and 32 factory examples without capture IDs. The validation and test data span two and nine inferred FabriD groups respectively. Identified groups and duplicate checks reduce leakage. An external mill, a different camera system or previously unseen rolls would give a stronger generalization check.

| ID | Class | Training boxes | Validation boxes | Test boxes |
|---:|---|---:|---:|---:|
| 0 | Needle Mark | 2,130 | 271 | 333 |
| 1 | Hole | 415 | 138 | 176 |
| 2 | Stain | 666 | 114 | 119 |
| 3 | Missing Yarn | 636 | 123 | 128 |
| | **Total boxes** | **3,847** | **646** | **756** |

Each label line has class ID followed by normalized center x/y, width and height. Example `1 0.50 0.40 0.10 0.20` denotes a Hole at center (320,192) on a 640×480 image, spanning 64×96 pixels. The final archive manifest determines the split even when a publisher path contains a different subset name.

**Source archives and licenses** [FabriD V5](https://data.mendeley.com/datasets/vncdwps24r/5) · [Fabric Anomaly Recognition](https://data.mendeley.com/datasets/h2ytgy2pmb/1) · [BDFD9 v3](https://data.mendeley.com/datasets/z49cc7zvfc/3) · [TSFabrics](https://doi.org/10.6084/m9.figshare.29573381) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Combined V2 source and split documentation](../../FiberVision_Combined_V2_Colab.md).

## Metrics and operating point

For class-aware box scoring, same-class candidates with intersection over union `IoU≥0.50` are eligible. A target and prediction may participate in at most one pair. Wrong-class spatial matches appear as cross-class errors. Precision is `TP/(TP+FP)`, recall is `TP/(TP+FN)`, and F1 is `2TP/(2TP+FP+FN)`. The 560-image sweep compared seven confidence thresholds. Higher thresholds reduced false positives while missing more annotated boxes.

| Confidence | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.10 | 30.00% | 24.61% | 27.04% |
| **0.15** | **39.66%** | **21.98%** | **28.29%** |
| 0.20 | 44.63% | 20.59% | 28.18% |
| 0.25 | 49.80% | 19.04% | 27.55% |
| 0.30 | 54.29% | 17.65% | 26.64% |
| 0.40 | 58.21% | 12.07% | 20.00% |
| 0.50 | 67.50% | 8.36% | 14.88% |

The selected micro F1 threshold is 0.15, with ties decided by higher confidence. Local validation mAP50 is 16.87% and mAP50–95 is 7.96%. Validation registered 142 correct boxes, 216 false positives and 504 missed annotations at 0.15. Of these correct boxes, 75 are Needle Mark, 37 Hole, 28 Stain and 2 Missing Yarn. Validation flagged none of the 147 clean images at this operating point. [Validation records](../evaluation/combined-v2/validation.json)

## Independent test results

| Defect | Precision | Recall | F1 | AP50 | AP50–95 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Needle Mark | 1.11% | 1.20% | 1.16% | 0.12% | 0.04% | 4 / 355 / 329 |
| Hole | 18.47% | 32.95% | 23.67% | 13.48% | 4.23% | 58 / 256 / 118 |
| Stain | 11.29% | 5.88% | 7.73% | 2.36% | 0.81% | 7 / 55 / 112 |
| Missing Yarn | 0.00% | 0.00% | 0.00% | 1.47% | 0.42% | 0 / 13 / 128 |
| **Overall** | **9.22%** | **9.13%** | **9.18%** | **4.36%** | **1.38%** | **69 / 679 / 687** |

Rows in the confusion matrix are ground truth and columns are predictions. The Background column captures an unmatched annotation. The Background row captures an unmatched prediction. Off-diagonal class cells are spatial matches with the wrong class and count as a false negative for the true class and a false positive for the predicted class.

| Truth ↓ / Predicted → | Needle Mark | Hole | Stain | Missing Yarn | Background |
|---|---:|---:|---:|---:|---:|
| Needle Mark | 4 | 1 | 0 | 0 | 328 |
| Hole | 0 | 58 | 10 | 0 | 108 |
| Stain | 0 | 4 | 7 | 0 | 108 |
| Missing Yarn | 0 | 0 | 0 | 0 | 128 |
| Background | 355 | 251 | 45 | 13 | 0 |

- **AP and mAP.** AP summarizes the precision–recall curve as confidence varies for a class and an IoU threshold. mAP50 averages class AP at 0.50. mAP50–95 averages over ten IoU thresholds from 0.50 to 0.95 and over classes. Native AP ran with a 0.001 confidence floor, so nonzero Missing Yarn AP can coexist with zero correct Missing Yarn detections at confidence 0.15.
- **Matched IoU.** The 69 successful boxes averaged 70.16% IoU. This describes the matched subset and should be read alongside 9.13% recall across all labeled boxes.
- **Image-level errors.** At least one prediction crossed threshold on 33 of 110 clean images (30.00%). Zero crossed threshold on 230 of 375 defective images (61.33%). These image-level outcomes do not count individual boxes.
- **Speed.** Batch-one evaluation on an Intel Core i5-11300H averaged 245.2 ms/image, p95 436.2 ms, or approximately 4.08 images/s across preprocessing, forward and postprocessing. Mean forward-only time was 237.8 ms. Upload, render and output writes have separate timings.
- **Interpretation.** A false negative can leave a fabric defect unreviewed. These results warrant manual review regardless of the detector output and do not establish suitability for automatic line clearance.

[Independent test JSON](../evaluation/combined-v2/test.json) · [Archived evaluation figure](../evaluation/combined-v2/evaluation.png) · [Validation lock](../evaluation/combined-v2/frozen-settings.json)

## Actual validation examples

![Original fabric, labeled hole and model prediction with 45.4% confidence](assets/hole-validation-comparison.png)

![Original fabric, labeled stain and model prediction with 81.1% confidence](assets/stain-validation-comparison.png)

These are selected validation examples. The left panel is the original view, the center shows ground truth and the right shows the real prediction. Each comparison derives from FabriD V5 by Sabbir Ahmed and coauthors, CC BY 4.0. Modifications are side-by-side layout, display resizing and annotations. Other validation examples include a predicted Hole at 85.5% with inadequate overlap and a Hole at 82.6% with zero overlap with any annotated box. Confidence alone does not verify localization. [Dataset credit](https://data.mendeley.com/datasets/vncdwps24r/5) · [License](https://creativecommons.org/licenses/by/4.0/) · [Demonstration report](../../FiberVision_Combined_V2_Demo.md)
