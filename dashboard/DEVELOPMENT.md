# FabricVision development plan

## Phase 1 — Repository audit

The workspace is an extracted repository without Git metadata. The first-party application consists of React and Vite, a single-worker FastAPI service, SQLAlchemy and Alembic, SQLite job history, filesystem artifacts, and PyTorch inference. Training, assessment, the Colab export, and verification scripts are separate from the service.

The detector is genuine. The 36-epoch YOLOv8n run has a checkpoint hash, training losses, random-initialization lineage, and reproducible held-out predictions. It reached 9.56% mAP50. At the frozen 10% threshold, full-frame inference matched 32 of 238 test instances. The overlapping-crop photo fallback matched 34 and produced 180 false detections. The supplied dataset covers Cut, Hole, Stain, and ThreadError. It has no verified clean controls and no distinct weaving or surface labels. Stain had zero recall at the validated threshold.

Keep the working upload limits, same-origin restrictions, single loaded detector, timestamp-aware video encoding, cancellable job scheduler, bounded webcam queue, persistent history, and artifact downloads. The current inference loader and frontend assume a fixed four-class scratch model. Dataset preparation requires a single fixed class map, and the old records embed machine-specific paths. Video aggregates boxes per frame, which overcounts persistent defects. Reports lack image-level clean/defective evidence and track-level summaries. The camera path has protocol evidence and needs separate physical-device verification. Output counts and visual status must come from model predictions and measured evaluation.

The host has four physical Intel CPU cores, eight logical cores, and CPU-only PyTorch. Training from scratch at 192 px has already underperformed, and increasing inference size on that checkpoint reduced validation mAP50. Data diversity, verified negatives, transferable features, and training input size are the priorities.

## Phase 2 — Dataset preparation

Acquire pinned, licensed textile archives. Combine compatible labels through reviewed source-specific maps. Keep publisher splits where supported, group repeated photos and each production burst before splitting, and quarantine conflicting or incomplete annotations. Empty annotations require documented clean status. Keep independently captured textile examples for final evaluation. Record per-class support, per-source coverage, file hashes, annotation conversions, and exclusions.

Research sources and remaining label gaps are documented in [DATASETS.md](DATASETS.md).

## Phases 3 and 4 — Model and evaluation

Train a transfer-learning detector with a CPU-sized preset and a CUDA preset. Use moderate geometry and lighting variation, source-aware class balancing, and validation-only checkpoint and threshold selection. Evaluate held-out localization and image-level decisions. Publish confusion matrices, per-class precision, recall, F1, AP and matched IoU, clean-image false alarms, defect misses, and latency. Retain the scratch model as a reproducible baseline.

Image classifiers such as EfficientNet or ResNet cannot supply defect location and can be evaluated separately for image-level quality. A MobileNet Faster R-CNN offers a two-stage comparison if compute is available. A compact YOLO detector is the first executable experiment because it handles several defects per image and shares the current CPU, video, and webcam inference path. Segmentation is justified only with consistent polygon or pixel annotations across the classes used in a segmentation model.

## Phases 5 through 9 — Application and verification

Load an evaluated checkpoint with its manifest and supported classes. Preserve older inspections and distinguish detected defects, clean assessments with evaluation evidence, and unresolved inspections. Aggregate spatial detections across video and live frames into tracks. Expose original and annotated images, defect counts, inspection summaries, training curves, model metrics, and exportable reports. Use configurable grading rules and report area measurements only at a supported level of precision.

Run real-model regression checks for media, invalid files, model loading, report downloads, history, matching and tracking. Exercise the browser and the physical camera when the host exposes them. Record the actual tests, deployment commands, training commands, measured results, and blockers.

## Execution result

The two CPU detector training runs, shared-validation selection, held-out evaluation and binary probe completed. The Windows service loaded the selected model into the existing inspection database and applied the summary migration. Photo, video, reports, browser playback and controlled live-capture checks passed. The physical camera opened and released in a separate Chrome probe. Factory-level accuracy remains open because the model misses many labels and the available supervised labels do not cover all required classes. [Release measurements and verification](PIPELINE.md)
