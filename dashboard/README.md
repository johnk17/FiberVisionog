# FiberVision

FiberVision is a local fabric inspection application. It draws boxes around suspected cuts, holes, stains, and thread faults and saves the annotated media, class scores, and inspection history. The React/TypeScript UI sends uploads to FastAPI and polls for results. Live camera frames travel over a WebSocket. FastAPI runs YOLO and stores job metadata in SQLite and artifacts under `runtime/storage`.

## Windows setup and application launch

In PowerShell, enter the dashboard directory. The existing installation stores Python, data, and weights on D:.

```powershell
Set-Location D:\FiberVision\FiberVision-main\dashboard
Test-Path .\.venv\Scripts\python.exe
```

For a fresh installation with a local copy of `uv` and Node.js, run the following. The installed environment used to measure this release includes Python 3.11 and Ultralytics 8.4.203.

```powershell
$env:UV_CACHE_DIR = "$PWD\runtime\uv-cache"
uv sync --locked --python 3.11
Set-Location frontend
npm.cmd ci --cache ..\runtime\npm-cache
npm.cmd run build
Set-Location ..
```

Start the validation-selected run from the dashboard directory:

```powershell
$experiment = 'runtime/full-supplied-20261125/experiment'
$selection = Get-Content "$experiment/selection.json" -Raw | ConvertFrom-Json
.\.venv\Scripts\python.exe -m scripts.run_local --run "$experiment/$($selection.selected)" --port 5173
```

Open **http://127.0.0.1:5173**. Choose **Photo**, select a close-up of the fabric, and click **Start inspection**. The calibrated minimum is set from the run's validation results. Lower settings expose more candidates for manual review. Camera capture requires browser permission. Keep the terminal running. If another FabricVision server is already using port 5173, close its terminal or choose another port in the command and browser URL.

To reproduce the earlier transfer deployment, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_local --run runtime/rebuild-20261118/transfer-supplied --port 5173
```

## Dataset audit

Source: `D:\FiberVision\FiberVision-main\data\data`. The included publishing metadata credits the Roboflow Fabric Defect Detection v2 export under CC BY 4.0.

| Split | Original JPEGs / labels | Valid independent images | Cut | Hole | Stain | ThreadError |
|---|---:|---:|---:|---:|---:|---:|
| Train | 2,000 / 2,000 | 522 | 133 | 146 | 63 | 269 |
| Validation | 500 / 500 | 490 | 167 | 141 | 160 | 184 |
| Test | 157 / 157 | 153 | 40 | 61 | 50 | 87 |

Class columns are retained instance counts. The full source was scanned. All retained records keep their supplied split. There were 657 shared capture IDs between original splits. Preparation reserved test captures first, then validation captures, and removed repeated captures from the other splits. In total, 1,471 duplicate or near-duplicate occurrences and 21 invalid bounding-box records were excluded. The scan found zero missing or orphan label files. All files have JPEG headers and square source dimensions of 460 or 640 pixels. Training has 4.3 times as many ThreadError instances as Stain instances.

The export mixes normalized YOLO `class x_center y_center width height` rows with normalized polygon points. Preparation checks finite coordinates, class IDs, nonzero areas, and image boundaries. Valid polygons become enclosing rectangles for a common detection target. Perceptual checks use both an image hash and RGB thumbnail similarity. Capture IDs and pixel hashes are disjoint among retained images. Identical fabric rolls or related captures without provenance can still cross splits.

See `runtime/full-supplied-20261125/dataset/audit.json`, `original-inventory.json`, and `manifest.jsonl` for the exclusion reasons, original dimensions, class distribution, and per-file evidence. Source files are read-only throughout preparation.

## Architecture and feature extraction

The archived detector was YOLOv8n, randomly initialized and trained for 12 epochs at 160 pixels. Thin features can occupy very few pixels at that resolution. The archived test found 1.05% mAP@50 and motivated re-evaluation under shared conditions. Its 1% operating threshold exposed many weak candidates.

The replacement experiment uses COCO-initialized YOLO11n. Its compact backbone extracts texture, edge, and shape patterns at several scales. Convolution and C3k2 blocks build the feature maps, SPPF pools local context, and C2PSA adds attention. The neck combines features at strides 8, 16, and 32, and the anchor-free head outputs four class scores and bounding-box distances. See the [Ultralytics YOLO architecture reference](https://docs.ultralytics.com/guides/yolo-architecture).

1. **Feature extraction.** Freezing backbone modules 0–10 keeps those weights and their batch-normalization statistics fixed. The neck and detection head learn the four fabric classes, with AdamW at a starting learning rate of 0.002.
2. **Selective fine-tuning.** The best feature-extraction checkpoint initializes stage 2. Layers 0–6 remain frozen. Layers 7–10 and the neck and head adapt at a starting learning rate of 0.0005.
3. **Selection.** Compare validation mAP@50–95 at the same input size, with mAP@50 as the tie-breaker. Freeze the validation-selected confidence and NMS settings before measuring test. Evaluate the original checkpoint on the same test images for comparison.

YOLO letterboxes to preserve aspect ratio, converts channels to RGB, and normalizes pixel values before inference. Box predictions are transformed back into source-image coordinates. The training loader applies bounded rotations, scaling, translations, flips, and mild exposure and noise changes to train only. YOLO applies matching geometric transforms to the boxes. Moderate class weighting offsets some of the Stain/ThreadError imbalance. Mosaic and mixup are disabled to preserve local fabric structure.

The loss combines CIoU box loss for overlap and geometry, binary cross-entropy for class scores, and distribution focal loss for precise box distances. Confidence is the detector's class score. NMS keeps the stronger boxes among overlapping candidates of the same class. The dashboard displays candidates for review and marks absent detections as unverified when clean-fabric performance is unavailable. See the [Ultralytics metrics reference](https://docs.ultralytics.com/guides/yolo-performance-metrics).

## Reproduce or resume training

```powershell
Set-Location D:\FiberVision\FiberVision-main\dashboard
$env:TEMP = (Resolve-Path runtime).Path
$env:TMP = $env:TEMP
.\.venv\Scripts\python.exe -u -m scripts.optimize --dataset runtime/full-supplied-20261125/dataset --output runtime/full-supplied-20261125/experiment --batch 4
```

For a new experiment choose a fresh output folder. The workflow uses the SHA-256-verified `runtime/model-sources/yolo11n.pt` and prepares the dataset if the prepared path is absent. It detects CUDA and available memory, defaults to a smaller batch when memory is tight, and keeps training and evaluation files on D:. This run uses 288 pixels, batch four, and a cosine learning-rate schedule. The workflow plans 16 feature-extraction epochs and 12 selective-tuning epochs. Each stage saves its best validation checkpoint and a separate atomic checkpoint containing optimizer state. Rerun the same command after interruption once a complete epoch has been saved. Completed stages are reused.

## Evaluation and limitations

Each run writes its training history to `results.csv`, loss plots to `results.png`, and measured split metrics to `validation.json` and `test.json` where applicable. `frozen-settings.json` records the confidence and NMS settings. Look in `metrics` for precision-recall and F1-confidence curves and in `examples` for held-out label/prediction pairs. The evaluation summary includes per-class AP, a confusion matrix, and batch-one timing. Precision and recall at the fixed confidence require a correct class and IoU of at least 0.50. mAP averages across classes and ranks predictions across confidence levels. mAP@50–95 additionally averages across IoU levels from 0.50 to 0.95.

Both training stages completed. Frozen-backbone YOLO11n won the new experiment on validation mAP@50–95.

| Validation candidate | Epochs | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|
| Original YOLOv8n scratch | 12 | 0.18% | 0.04% |
| Frozen-backbone YOLO11n | 16 | 15.67% | 5.40% |
| Selectively fine-tuned YOLO11n | 12 additional | 16.02% | 5.31% |

The checkpoints below were evaluated on the audited 153-image test set at a shared 288-pixel input size. Precision, recall, and F1 use each run's validation-selected confidence.

| Checkpoint | Confidence | Precision | Recall | F1 | mAP@50 | mAP@50–95 | ThreadError AP@50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original YOLOv8n scratch | 5% | 3.97% | 2.10% | 2.75% | 0.36% | 0.05% | 0.05% |
| Earlier YOLO11n transfer | 15% | 23.91% | 13.87% | 17.55% | 17.85% | 6.69% | 2.07% |
| Selected frozen-backbone YOLO11n | 15% | 22.97% | 14.29% | 17.62% | 14.71% | 5.45% | 3.00% |

The earlier transfer model's training and validation each contained one extra same-split near-duplicate. The test images are identical. That checkpoint had higher overall test mAP and lower ThreadError AP. The new experiment selected exclusively on validation, within the three listed candidates. The selected weights are at `runtime/full-supplied-20261125/experiment/frozen-backbone/weights/best.pt`. This run measured 15.43 ms per image for model inference in batched CPU evaluation, and 38.77 ms mean and 45.42 ms p95 for batch-one preprocessing, inference, and postprocessing.

The selected checkpoint's test AP@50 was 30.50% for Cut, 20.12% for Hole, 5.22% for Stain, and 3.00% for ThreadError. Its operating-point precision and recall correspond to 34 correct detections, 114 unmatched or misclassified predictions, and 204 missed or misclassified targets. The application correctly localized examples from all four classes during integration verification. The uploaded finished-seam photograph produced zero detections and was flagged for review.

The run directory contains the selection decision, training and validation losses, independent test metrics, and visuals. `runtime/full-supplied-20261125/final-verification` contains media and upload verification evidence. A deliberate training interruption after epoch 3 was recovered from the saved optimizer checkpoint and resumed at epoch 4.

The original dataset contains zero independently verified clean images. Normal-fabric false-alarm rates and clean clearance are therefore unmeasured. The ThreadError labels primarily cover weaving faults and provide limited evidence for loose yarn protruding from a finished garment seam. Factory deployment and accuracy under new cameras, lighting, and fabrics require separate evaluation. Future data collection should include clean and defective garments under the same capture conditions and split by garment or fabric roll.

For earlier experiments and architecture variants, see [PIPELINE.md](PIPELINE.md) and [DATASETS.md](DATASETS.md).

For the expanded real-world dataset, collection and annotation audit, and resumable YOLOv8m GPU workflow, see the [expanded dataset notes](DATASETS.md#expanded-dataset-and-gpu-experiment).
