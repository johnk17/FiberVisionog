# FiberVision – Fabric Defect Detection System

FiberVision is a local, experimental object detection dashboard for fabric quality inspection. It accepts photos, recorded video, and browser camera frames. Operators can see bounding boxes, class names, confidence scores, annotated media, and inspection history. Every inspection requires review, including frames with no boxes.

## Current model and dataset

Combined V2 uses COCO-initialized Ultralytics YOLOv8s, fully fine-tuned in FP32 at a 960-pixel input setting. Its class IDs are 0 Needle Mark, 1 Hole, 2 Stain, and 3 Missing Yarn. The dataset contains 2,147 training, 560 validation, and 485 independent test images. Validation selected confidence 0.15. On the independent test, box precision was 9.22%, recall 9.13%, F1 9.18%, mAP50 4.36%, and mAP50–95 1.38%. The clean-image false-positive rate was 30.00%. Use the system to demonstrate localization and support manual review.

- [Current Colab configuration and reproducibility notebook](FiberVision_Combined_V2_Colab.ipynb)
- [Dataset sources and preparation](FiberVision_Combined_V2_Colab.md)
- [Evaluation and demonstration notes](FiberVision_Combined_V2_Demo.md)
- [Validation and independent test records](docs/evaluation/combined-v2)
- [University presentation and technical preparation guide](docs/project-documentation/FIBERVISION_COMPLETE_TECHNICAL_GUIDE.md)

## Install and start on Windows

Clone using an account that can access the private repository. Use Python 3.11, [uv](https://docs.astral.sh/uv/), and Node.js with npm.

```powershell
git clone https://github.com/johnk17/FiberVisionog.git
Set-Location FiberVisionog/dashboard
uv sync --locked --python 3.11
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
```

Obtain the trusted Combined V2 `best.pt` from the project owner. Its verified local SHA-256 is `0e99b111e11d3b5096734f7f6705bd334cdbea4c834ac73208fc5db1ef5d4eff`. Place it at `dashboard/runtime/combined-v2/best.pt` in the checkout. Git tracks source, configuration, and small evaluation records. Access to the checkpoint and dataset is managed separately.

```powershell
.\.venv\Scripts\python.exe -m scripts.combined_v2_demo import --checkpoint runtime/combined-v2/best.pt
Copy-Item ../docs/evaluation/combined-v2/* runtime/combined-v2/demo/
$env:FV_COMBINED_V2_DEMO = (Resolve-Path runtime/combined-v2/demo).Path
$env:FV_DEVICE = 'cpu'
$env:FV_PORT = '5173'
$env:FV_DATABASE_URL = "sqlite:///$($env:FV_COMBINED_V2_DEMO.Replace('\','/'))/inspection.db"
$env:FV_STORAGE = Join-Path $env:FV_COMBINED_V2_DEMO 'inspections'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 5173 --workers 1 --ws-max-size 4194304 --ws-max-queue 1 --limit-concurrency 16
```

Open [127.0.0.1:5173](http://127.0.0.1:5173). Choose **Photo**, **Video**, or **Camera**. For photos, use **Show original** and **Show annotations** to compare views. Use **Reports** for saved inspections and **Model performance** for validation and independent test results. Camera capture requires browser permission.

## Technology stack

| Component | Technology |
| --- | --- |
| Browser | React, TypeScript, HTML, CSS, Vite |
| Local API | Python, FastAPI, Starlette, Uvicorn, HTTP multipart and WebSocket |
| Model | Ultralytics, PyTorch, TorchVision, YOLOv8s |
| Media and arrays | Pillow, OpenCV, NumPy, PyAV |
| Persistence | SQLite, SQLAlchemy, Alembic, local files |
| Training environment | Google Colab, NVIDIA Tesla T4 and CUDA |
| Build and checks | uv, npm, pytest, Git |

The browser sends uploaded files by HTTP and camera JPEG frames by WebSocket. The backend decodes media, runs inference, draws boxes and saves results. Job metadata is recorded in SQLite. The frontend build is served by the local API process.

| Path | Contents |
| --- | --- |
| `dashboard/frontend` | Browser interface |
| `dashboard/backend` | API, detector, media handling, tracking and reporting |
| `dashboard/alembic` | Database migrations |
| `dashboard/scripts/combined_v2_demo.py` | Checkpoint import and offline evaluation |
| `dashboard/tests` | Application and pipeline checks |
| `docs/evaluation/combined-v2` | Measured model results and dashboard records |

See [source and licensing notes](dashboard/DATASETS.md) before sharing dataset assets.
