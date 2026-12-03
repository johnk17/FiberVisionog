# FiberVision technology stack

The current configuration serves the Combined V2 YOLOv8s detector through a local Windows process. Training ran in a separate Google Colab GPU environment. The recorded independent evaluation and the local demonstration use CPU inference.

| Technology | Role and mechanism | Project implementation |
|---|---|---|
| Python 3.11 | Orchestrates inference, file handling, evaluation, and typed API contracts | `dashboard/backend`, `dashboard/training`, `dashboard/scripts` |
| TypeScript, HTML, CSS | Typed browser state and API responses, semantic markup and responsive styling | `frontend/src/api.ts`, `main.tsx`, `style.css`, `workspace-theme.css` |
| React 19 | Components re-render from state. Hooks manage loading, polling, media capture and cleanup | `main.tsx`, `evaluation.tsx`, `inspection-details.tsx` |
| Lucide React | Supplies icons for inspection controls and navigation | `main.tsx` |
| Vite, React plugin, Tailwind Vite plugin | Build the frontend bundle. The Vite development proxy forwards HTTP and WebSocket traffic to the API. Local serving uses the built `dist` | `vite.config.ts`, `package.json` |
| FastAPI, Starlette, AnyIO, Uvicorn | FastAPI defines typed routes. Starlette supplies ASGI responses, origin/host middleware primitives, WebSockets and static files. AnyIO supports asynchronous work and cancellation. Uvicorn serves the application on loopback | `backend/main.py` |
| HTTP multipart and JSON | Upload media and settings, return a job ID, then poll job state. JSON holds boxes, confidence scores, timing and evaluation metrics | `POST /api/inspect`, `GET /api/jobs/{id}`, `GET /api/evaluation` |
| Browser MediaDevices, Canvas and WebSocket | Capture camera frames, encode them as JPEG, send binary data and receive annotated results. Limiting pending frames controls queue growth | `frontend/src/main.tsx`, `backend/main.py` |
| SQLite, SQLAlchemy, Alembic | SQLite stores job metadata locally. SQLAlchemy provides ORM access and transactions. Alembic applies schema migrations during startup | `backend/db.py`, `backend/main.py`, `dashboard/alembic` |
| Pillow | Reads image headers and supported photo formats, applies EXIF orientation, then converts to RGB before handoff to the media pipeline | `backend/jobs.py` |
| OpenCV | Decodes camera JPEG, annotates model boxes and text in BGR arrays, encodes JPEG output and writes image previews | `backend/inference.py`, `backend/main.py`, `backend/jobs.py` |
| NumPy | Represents pixels as arrays, handles box and IoU operations, aggregates metrics | `backend/inference.py`, `training/assess.py` |
| PyAV and FFmpeg | Accesses container timestamps, decodes videos into BGR frames and encodes annotated H.264 MP4. The video branch keeps relative timestamps and omits audio | `backend/jobs.py` |
| Ultralytics 8.4.203 | Loads the checkpoint and executes letterbox, detection, NMS and native validation. The Colab notebook defines transfer learning and training | `backend/combined_v2.py`, `backend/inference.py`, `FiberVision_Combined_V2_Colab.ipynb` |
| PyTorch and TorchVision | PyTorch represents tensors, runs the CNN and computes training gradients. TorchVision provides native vision operations available to Ultralytics. The active demo uses the standard detection post-processing path | Ultralytics runtime and `dashboard/uv.lock` |
| YOLOv8s | One-stage, anchor-free, four-class detector with three feature scales | Validated Combined V2 `best.pt`, `backend/combined_v2.py` |
| Google Colab, CUDA, NVIDIA Tesla T4 | CUDA accelerated FP32 tensor operations and optimization during the completed training run | Combined V2 notebook and run metadata |
| Matplotlib and PyYAML | Generate the evaluation figure and parse dataset/configuration YAML | `training/assess.py`, dataset builders |
| uv, npm, Git, pytest, httpx | Resolve locked dependencies, build UI, version source, run automated checks and exercise HTTP routes | `uv.lock`, `package-lock.json`, `dashboard/tests` and verification scripts |

## Why these components fit

React and TypeScript express the job and camera lifecycle in a small client. FastAPI exposes asynchronous HTTP and WebSocket endpoints while blocking media and inference work runs outside the event loop. SQLite supports durable local records without a separate server. Ultralytics supplies components whose model and box geometry can be checked against standalone inference. PyAV gives access to source timing, which is necessary to align frame results and seek position. A single local host serves the build and the API, keeping browser capture and result transport within the workspace.

Browser development proxying and the built frontend are two ways to serve the same interface. The verified demonstration uses the built frontend on `127.0.0.1:5173` and one Uvicorn worker. The optional infrastructure or experimental dependencies elsewhere in the workspace are outside the Combined V2 runtime described here.

**Verify against** [Python dependencies](../../dashboard/pyproject.toml), [frontend dependencies](../../dashboard/frontend/package.json), [server routes](../../dashboard/backend/main.py), [video processing](../../dashboard/backend/jobs.py), and [run configuration](../../FiberVision_Combined_V2_Colab.ipynb).
