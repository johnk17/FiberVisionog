# FiberVision — AI-Based Fabric Defect Detection System

FiberVision inspects fabric photos, recorded video, and live camera frames for surface defects. It runs locally, draws labeled bounding boxes, and saves annotated media and inspection reports for human review.

## Problem and objectives

Small tears, yarn faults, and stitching defects are easy to miss during manual inspection. FiberVision aims to make candidate defects easier to locate, make inspection results reproducible, and measure where the detector fails. The dashboard provides photo, video, and camera inspection, an inspection history, JSON and CSV exports, and a model performance page.

## System architecture

~~~mermaid
flowchart LR
  A[Photo, video, or browser camera] --> B[React and TypeScript dashboard]
  B -->|HTTP upload or WebSocket frames| C[FastAPI inspection service]
  C --> D[Image decode and resize]
  D --> E[YOLOv8m detection]
  E -->|Boxes, classes, confidence| C
  C --> F[SQLite job history and local artifacts]
  C -->|Annotated images, video, and reports| B
~~~

The frontend uses React, TypeScript, and Vite. The backend uses Python, FastAPI, Uvicorn, SQLAlchemy, and SQLite. The model pipeline uses Ultralytics, PyTorch, OpenCV, Pillow, and PyAV.

## Model and training

YOLOv8m is a one-stage detector. The convolutional backbone extracts texture and edge features, the neck combines information across scales, and the anchor-free detection head predicts boxes and classes. Non-maximum suppression reduces duplicate boxes before annotations are drawn in source-image coordinates.

The feature-extraction stage starts with COCO-pretrained YOLOv8m, freezes modules **0–9** of the backbone, and trains the neck and head on the fabric labels. Training used a **640 × 640 input setting**, batch size **8**, AdamW, cosine learning-rate decay, and GPU mixed precision. Modest training-only exposure, scale, translation, and rotation changes help preserve thin yarn details. The selective fine-tuning configuration freezes modules **0–6**, allows deeper backbone adaptation, and lowers the learning rate. Validation selects whether the second stage improves on the feature-extraction checkpoint.

The verified Colab run completed **16 of 30 planned feature-extraction epochs**. Epoch **14** produced the best checkpoint. Selective fine-tuning is configured but has no completed YOLOv8m result in this snapshot. The saved optimizer checkpoint resumes at epoch 17.

## Dataset

The v4 audit identifies **15,184 images**, **18 classes**, **3,243 verified clean images**, and **20 LooseThread training images**. The fingerprint prefix is **65b1ec1a845e**. Preparation validates bounds and class IDs, converts compatible polygons and masks to YOLO boxes, checks duplicate pixels and related captures, and keeps validation and test captures separate from training.

| Split | Images | Verified clean |
|---|---:|---:|
| Training | 10,074 | 2,217 |
| Validation | 2,776 | 448 |
| Independent test | 2,334 | 578 |

**Defect classes:** Cut, Hole, Stain, ThreadError, Weaving, Surface, BrokenThread, BrokenStitch, SkippedStitch, StitchSagging, SeamDefect, Knot, LooseThread, RawEdge, OpenStitch, DamagedSelvedge, OpenSeam, and Snag.

See the [class and source audit](docs/evaluation/yolov8m/dataset-audit-v4.json) and the [dataset preparation and licensing notes](dashboard/DATASETS.md).

## Measured performance

The archived epoch-14 Colab validation result was **15.70% mAP@50** and **6.32% mAP@50–95**. A separate CPU presentation benchmark preselected **81 validation images** and **82 held-out test images**. Confidence was tuned on validation. On the 82-image benchmark, YOLOv8m full-frame achieved **20.33% mAP@50**, **7.74% mAP@50–95**, and **21.52% box F1** at the deployed **5% confidence**.

The comparison below uses the **43 held-out images** relevant to the four classes common to both models. F1 uses the validation-selected confidence for each mode. CPU latency is measured over each mode's evaluation cohort.

| Mode | Shared-class F1 | Shared-class mAP@50 | Mean CPU time |
|---|---:|---:|---:|
| YOLOv8m full-frame | 18.92% | 20.25% | 336 ms/image |
| YOLOv8m full-frame plus tiles | 15.87% | 24.01% | 1,666 ms/image |
| YOLO11n full-frame | 9.30% | 13.54% | 29 ms/image |

Full-frame YOLOv8m was selected on shared-class validation F1. The sampled results are separate from the full 2,334-image test split. Both YOLOv8m modes missed all seven labeled loose threads in the held-out sample. At the deployed threshold the model flagged defects on 4 of 14 verified clean test images. Use the detector to support review. Future work includes collecting more positive thin-thread examples, completing selective fine-tuning, and rerunning the full independent evaluation.

[Validation report](docs/evaluation/yolov8m/validation.json) · [Test report](docs/evaluation/yolov8m/test.json) · [Model comparison](docs/evaluation/yolov8m/comparison.json)

![Training curves, held-out average precision, confusion matrix, precision and recall](docs/evaluation/yolov8m/evaluation.png)

[Archived Model performance screenshot](docs/screenshots/archived-model-performance.png) from the earlier YOLO11n dashboard. The current source uses the plum and persimmon redesign.

## Install and run

Clone the private repository using GitHub’s **Code** menu with an account that has access. From the clone, use a Python 3.11 environment and Node.js with npm. The following PowerShell commands install the locked Python dependencies and build the frontend.

~~~powershell
git clone https://github.com/johnk17/FiberVision-private.git
cd FiberVision-private/dashboard
uv sync --locked --python 3.11
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
~~~

If you use pip, create a Python 3.11 virtual environment and install with `.venv\Scripts\python.exe -m pip install -r requirements.txt`. Run the tests with `.venv\Scripts\python.exe -m pytest -q`.

Obtain the presentation checkpoint **best.pt** from the project owner's saved Colab/Kaggle run. Place it at `kaggle-checkpoints/best.pt` next to the `dashboard` directory. Its SHA-256 is `78e0a7f91f0f635ccf681720b6bc572cba7d8235550bb21e8b380c66328a3eeb`. Keep `resume.pt`, `last.pt`, `args.yaml`, and `results.csv` separately for training continuation. The checkpoint and training dataset are distributed separately with appropriate access.

From `dashboard`:

~~~powershell
$env:FV_MODEL = (Resolve-Path ../kaggle-checkpoints/best.pt).Path
$env:FV_RECORDS = (Resolve-Path ../docs/evaluation/yolov8m).Path
$env:FV_PORT = '5173'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5173 --workers 1 --ws-max-size 4194304 --ws-max-queue 1 --limit-concurrency 16
~~~

Open [the local dashboard](http://127.0.0.1:5173). Start with a close-up fabric image. Live camera inspection requires browser camera permission. The browser shows the model loading error if weights are missing or fail verification.

## Resume or reproduce training

- **Colab:** Open [expanded-yolov8m-colab.ipynb](dashboard/notebooks/expanded-yolov8m-colab.ipynb), select a GPU runtime, and place the verified `fibervision-expanded-gpu.zip` in `MyDrive/FiberVision/`. The notebook checks the v4 fingerprint and saves checkpoints in the versioned Drive run folder.
- **Kaggle:** Open [expanded-yolov8m-kaggle.ipynb](dashboard/notebooks/expanded-yolov8m-kaggle.ipynb), attach the verified ZIP as a private input, then attach the trusted Colab checkpoint export with `best.pt`, `resume.pt` or `last.pt`, `args.yaml`, and `results.csv`. Select a T4 accelerator and follow the notebook’s verification and resumption cells.
- **Data preparation:** Use the source manifests and commands in [DATASETS.md](dashboard/DATASETS.md). The v4 merge code is in [merge_fabric_v4.py](dashboard/training/merge_fabric_v4.py). The verification ZIP contains the prepared splits, training code, and pinned pretrained asset. Access to the verified bundle or original publisher archives is needed for reproduction.

## Project structure

| Path | Contents |
|---|---|
| `dashboard/frontend` | React UI, styling, and API client |
| `dashboard/backend` | API, model loading, inference, tracking, and reporting |
| `dashboard/alembic` | Database migrations |
| `dashboard/training` | Importers, audit, data preparation, training, and model evaluation |
| `dashboard/scripts` | Local execution, packaging, benchmarking, and verification |
| `dashboard/notebooks` | Colab and Kaggle GPU workflows |
| `dashboard/tests` | Regression and contract tests |
| `docs/evaluation/yolov8m` | Curated audit, measured results, and visual report |

## Sources and acknowledgements

Acknowledgements to the [original FiberVision project](https://github.com/hafan-961/FiberVision), the Ultralytics and PyTorch contributors, and the researchers and publishers who supplied the fabric datasets. The Roboflow Fabric Defects v4, garment COCO, StitchingNet-Seg, FabriD, and BDFD9 sources list CC BY 4.0. AITEX AFID has publisher research and attribution terms. StitchingNet’s classification release lists CC BY-NC 4.0 and is separate from the detector data. See [source URLs, citations, and license notes](dashboard/DATASETS.md) before using or redistributing dataset assets.
