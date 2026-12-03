# FiberVision Combined V2 demonstration

Combined V2 runs in an opt-in local demonstration mode. The app uses YOLOv8s at a 960-pixel input setting in FP32. It displays candidate boxes with class and confidence, and sends all inspections to manual review. A result with zero detections does not establish that the fabric is defect-free.

| Class ID | Defect |
|---:|---|
| 0 | Needle Mark |
| 1 | Hole |
| 2 | Stain |
| 3 | Missing Yarn |

## Start the app

Run in PowerShell. The backend serves the built frontend at **http://127.0.0.1:5173**. Keep the terminal open while using the app.

```powershell
Set-Location D:\FiberVision\FiberVision-main\dashboard
npm.cmd --prefix frontend run build
$env:FV_COMBINED_V2_DEMO = (Resolve-Path runtime/combined-v2/demo).Path
$env:FV_DEVICE = 'cpu'
$env:FV_PORT = '5173'
$env:FV_DATABASE_URL = "sqlite:///$($env:FV_COMBINED_V2_DEMO.Replace('\','/'))/inspection.db"
$env:FV_STORAGE = Join-Path $env:FV_COMBINED_V2_DEMO 'inspections'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5173 --workers 1 --ws-max-size 4194304 --ws-max-queue 1 --limit-concurrency 16
```

Use **Inspect → Photo** and upload an original from a category inside [demonstration-images](dashboard/runtime/combined-v2/demo/demonstration-images). Use **Show original** and **Show annotations** to compare the two images. Each sample folder also contains a comparison against ground truth and raw model coordinates. Select **Model performance** for the validation sweep and independent test metrics. Video and camera use the same model and threshold. Camera access requires browser permission.

## Reproduce the offline evaluation

From `dashboard`, import the trusted Colab download into a new directory only if the demonstration directory is absent. The command records the SHA-256 and verifies that the original file and installed copy match. It also checks the checkpoint archive, class IDs, YOLOv8s layer and tensor shapes, FP32 training settings and best-epoch metric. Use the original Drive ZIP with its checksum if a Drive-side comparison is required.

```powershell
.\.venv\Scripts\python.exe -m scripts.combined_v2_demo import --checkpoint 'runtime/combined-v2/best (1).pt'
.\.venv\Scripts\python.exe -m scripts.combined_v2_demo validation
.\.venv\Scripts\python.exe -m scripts.combined_v2_demo test
```

Validation evaluates 560 images at all seven requested thresholds. Class-aware, one-to-one matches at IoU ≥ 0.50 determine micro precision, recall and F1. Highest validation micro F1 selects the confidence, with the higher confidence winning a tie. The independent 485-image test uses the frozen confidence, 960 input setting, class-aware NMS at IoU 0.70 and up to 300 predictions per image. Ultralytics measures AP across confidence levels with a 0.001 prediction floor. Batch-one latency covers preprocessing, model inference and postprocessing.

The runner verifies the existing archive and copies only the required split to temporary storage. Each copied image and label must match the manifest. It does not call a training entry point. Restart the server after recording new evaluation results so the app loads the updated evaluation and threshold together.

## Validation results

The checkpoint’s embedded training history records 35 epochs, with the best mAP50–95 at epoch 15. The imported file passed ZIP CRC, native load, class mapping and layer and tensor checks. The SHA-256 below was measured on the local download and checked against the installed copy. A Drive-side checksum was unavailable. [Checkpoint verification](dashboard/runtime/combined-v2/demo/checkpoint-verification.json)

`0e99b111e11d3b5096734f7f6705bd334cdbea4c834ac73208fc5db1ef5d4eff`

| Confidence | Precision | Recall | F1 | TP | FP | FN |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 | 30.00% | 24.61% | 27.04% | 159 | 371 | 487 |
| **0.15** | **39.66%** | **21.98%** | **28.29%** | **142** | **216** | **504** |
| 0.20 | 44.63% | 20.59% | 28.18% | 133 | 165 | 513 |
| 0.25 | 49.80% | 19.04% | 27.55% | 123 | 124 | 523 |
| 0.30 | 54.29% | 17.65% | 26.64% | 114 | 96 | 532 |
| 0.40 | 58.21% | 12.07% | 20.00% | 78 | 56 | 568 |
| 0.50 | 67.50% | 8.36% | 14.88% | 54 | 26 | 592 |

Local validation measured 16.87% mAP50 and 7.96% mAP50–95. Confidence 0.15 produced 75 Needle Mark, 37 Hole, 28 Stain and 2 Missing Yarn matches. Missing Yarn recall was 1.63% on 123 annotated boxes. No prediction crossed the threshold on the 147 clean validation images. The 216 box false positives include a Hole prediction at 85.5% confidence that failed the 0.50 IoU match and a Hole prediction at 82.6% confidence with zero overlap against the labeled defects. [Validation metrics](dashboard/runtime/combined-v2/demo/validation.json) · [Matches and error images](dashboard/runtime/combined-v2/demo/examples.md) · [All validation box errors](dashboard/runtime/combined-v2/demo/validation-errors.json)

## Independent test results

All 485 images were evaluated at the frozen 0.15 confidence. The detector matched 69 boxes, produced 679 box false positives and missed 687 annotated boxes. It flagged 33 of the 110 clean test images (30.00%) and produced zero boxes on 230 of the 375 images with annotated defects (61.33%). Missing Yarn had zero matches across 128 test annotations. These results support a controlled demonstration with manual review. [Machine-readable test report](dashboard/runtime/combined-v2/demo/test.json) · [Evaluation figure](dashboard/runtime/combined-v2/demo/evaluation.png)

| Defect | Precision | Recall | F1 | AP50 | AP50–95 | TP / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Needle Mark | 1.11% | 1.20% | 1.16% | 0.12% | 0.04% | 4 / 355 / 329 |
| Hole | 18.47% | 32.95% | 23.67% | 13.48% | 4.23% | 58 / 256 / 118 |
| Stain | 11.29% | 5.88% | 7.73% | 2.36% | 0.81% | 7 / 55 / 112 |
| Missing Yarn | 0.00% | 0.00% | 0.00% | 1.47% | 0.42% | 0 / 13 / 128 |
| **Overall** | **9.22%** | **9.13%** | **9.18%** | **4.36%** | **1.38%** | **69 / 679 / 687** |

Overall precision, recall and F1 are micro-averaged across boxes at the frozen threshold. The overall AP columns are mAP across the four classes. AP uses the full measured confidence range, including detections below 0.15. The mean batch-one CPU pipeline time was **245.2 ms/image** (4.08 images/s, p95 436.2 ms), with **237.8 ms/image** spent in the model forward pass. Timing on the Intel Core i5-11300H excludes Windows application upload, file output and rendering.

### Box confusion matrix

Rows are labeled classes and columns are predictions. The Background column counts unmatched labels, and the Background row counts unmatched predictions. The off-diagonal defect cells count matched locations with an incorrect class.

| Labeled ↓ / Predicted → | Needle Mark | Hole | Stain | Missing Yarn | Background |
|---|---:|---:|---:|---:|---:|
| Needle Mark | 4 | 1 | 0 | 0 | 328 |
| Hole | 0 | 58 | 10 | 0 | 108 |
| Stain | 0 | 4 | 7 | 0 | 108 |
| Missing Yarn | 0 | 0 | 0 | 0 | 128 |
| Background | 355 | 251 | 45 | 13 | 0 |

## Application verification

The Windows app loaded the pinned checkpoint at 960 pixels and served the production frontend build. The four validation demonstration uploads matched the stored prediction coordinates, class IDs and confidences. A zero-box inspection produced the manual-review message. Direct YOLO output also matched the app on a 15-frame video and a recorded fabric frame through the camera endpoint. Chrome verified photo upload and the original/annotated toggle, video playback and seeking, reports, the model-performance dashboard and live capture with a recorded fabric stream. A separate probe opened and released the physical webcam. The existing dashboard suite passed 54 tests. [Live photo checks](dashboard/runtime/combined-v2/demo/live-photo-verification.json) · [Model parity](dashboard/runtime/combined-v2/demo/verification/parity.json) · [Browser checks](dashboard/runtime/combined-v2/demo/verification/browser-verification.json) · [Physical camera probe](dashboard/runtime/combined-v2/demo/verification/physical-camera-verification.json)

## Restore the previous presentation model

Stop the demonstration server. Run these commands from `dashboard` to serve the previous evaluated YOLOv8m at the same URL.

```powershell
Remove-Item Env:FV_COMBINED_V2_DEMO,Env:FV_RELEASE,Env:FV_DATABASE_URL,Env:FV_STORAGE -ErrorAction SilentlyContinue
$env:FV_MODEL = (Resolve-Path ../kaggle-checkpoints/best.pt).Path
$env:FV_RECORDS = (Resolve-Path ../docs/evaluation/yolov8m).Path
$env:FV_PORT = '5173'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5173 --workers 1 --ws-max-size 4194304 --ws-max-queue 1 --limit-concurrency 16
```
