# FabricVision delivery status

Updated 2026-11-07 (Asia/Kolkata). **Overall: BLOCKED on required browser/physical-camera verification; not fully complete.** Local implementation, scratch checkpoint, measured evaluation and real-model backend verification are delivered. No external publication.

On 2026-11-07, the user directed: “Continue and document browser verification as blocked.” Browser automation remains unavailable. Subsequent user-supplied screenshots provide the limited manual evidence recorded below; they do not establish that all original browser completion requirements passed.

Manual verification is in progress at the user's request. The local app was restarted on 127.0.0.1:8000 and its API confirmed the documented scratch model is ready. A user-supplied screenshot shows a completed photo result with boxes, class names, confidence scores and download controls. A second screenshot shows History listing 47 saved inspections with status, threshold and View result controls. The user subsequently confirmed reopening a saved result and supplied downloaded JSON matching the documented checkpoint, with no detections at 87% confidence. Image download and persistence after browser refresh still await confirmation; video and physical camera checks will follow. Evidence is in `records/user-verification.json`, separate from automated checks.

| Area | Status | Evidence and limits |
|---|---|---|
| Data | VERIFIED | Originals 2000/500/157; prepared 523/491/153; 1469 duplicates +21 invalid boxes excluded; 1148 polygon conversion events. `records/audit.json`, `manifest.json`, `conversions-exclusions.jsonl`; original hash and prepared disjointness tests pass. Perceptual/scene overlap not evaluated. |
| Scratch training | VERIFIED, limited baseline | 12 epochs, YAML nano/random, pretrained=False, seed42, CPU/M1/8GB,160px. `records/lineage.json`, local `runs/scratch-cpu-v2`, `checkpoints/scratch.pt`. Checkpoint SHA256 5a42fe0ab613a04e45ab7a3a83a11ac2d6f17c546d77ee698dd2ce830ca7e149. External checkpoint reads blocked; only own best/last reloaded. Initial wrapper hash captured; actual four-class trainer initial tensor hash not captured for this run. Current entry point captures it for future runs. |
| Photo | PARTIALLY VERIFIED in browser | User screenshot shows selected fabric, a 1% confidence control, annotated boxes/classes/confidence and Completed status. Local matching jobs use the documented checkpoint. Reopening a saved result and JSON download are user-confirmed, with matching downloaded JSON supplied. Annotated-image download and the full upload interaction were not observed. `records/user-verification.json`, `live-verification.json`, `verification.json`. Low scores and overlapping boxes do not establish accurate detection. |
| Video | BLOCKED at browser gate | Sequential60-frame VFR fixture, all source-relative timestamps preserved (max error0s in fixture), H264/yuv420p, faststart,206/416 range responses verified. Cancellation finalized7 decodable frames in recorded ASGI check. Actual browser playback/seeking/upload/progress unverified. Timestamp/encoder integration failure was found and fixed. |
| Camera | BLOCKED at browser/physical-device gate | Real model over actual WebSocket verified;16 received/2processed/13replaced/1inflight discarded during burst test; slot rejects another inspection409. Disconnect cleanup failure was fixed. This uses recorded images, not a camera. getUserMedia, physical preview, browser Stop/navigation/permission-denial and actual track cleanup are not verified. |
| Persistence | VERIFIED at backend | Alembic0001 applied to SQLite; real jobs/files/JSON retained; startup marks seeded interrupted running job aborted; real HTTP service restarted successfully and existing history retained. History list rendering is confirmed by a user screenshot. Reopening a saved result is user-confirmed; browser refresh persistence remains unverified. |
| Evaluation | VERIFIED | Validation threshold0.01 frozen before final test;153 held-out images. Per-class P/R/AP and raw timing in `records/test.json`. MeanP30.233%,R4.880%,mAP50 1.050%,mAP50–95 0.220%. Very low accuracy. Factory:Not evaluated. Normal false-alarm rate:Not measured. No tuning after final test. |
| Frontend | PARTIALLY VERIFIED | Production build and HTTP200 pass. User screenshots confirm the Inspect photo result and History list render in a browser. Reopening a saved result and JSON download are user-confirmed. Image downloads, other pages, responsive behavior and remaining interactions are unverified. |
| Colab fallback | UNFINISHED verification | `notebooks/scratch-colab.ipynb`, bundle script and CUDA-native torch workflow delivered. Notebook structure/source checks only; no Colab execution or freeGPU allocation verified. |
| Packaging | BLOCKED execution | Dockerfile +Compose delivered; `docker compose config --quiet` passes. Docker daemon unavailable: `~/.docker/run/docker.sock` absent. Build/runtime unverified. Training/GPU/MPS remain outsideDocker. |
| Reference | BLOCKED reference lookup | `FABRICVISION_REFERENCE.md` absent in initial workspace; no repository instructions/previous implementation found. Independent work completed. |

## Executed verification

- `uv run pytest -q`: **10 passed**. Pretrained input rejection, data hashes/disjointness, traversal, missing-model503, real storage fault507 and lock release. No mocked predictions.
- `npm run build`: TypeScript and production Vite build pass.
- `uv run python -m scripts.verify`: genuine-model ASGI checks pass, evidence `records/verification.json`.
- `uv run python -m scripts.verify_live`: genuine-model localhost HTTP/WebSocket/video checks pass, evidence `records/live-verification.json`.
- Browser tools: inventory and attempted in-app browser creation report **“The browser access host is unavailable.”** Native Chrome getApp timed out at30s and60s. Direct browser automation remains blocked. A later user-supplied screenshot was inspected and confirms the limited photo result display described above; downloads, other pages, video and physical camera remain unverified.
- Docker: Compose config passes; `docker info` fails because daemon socket is absent.

The service is running on127.0.0.1:8000 for the current manual verification handoff. Restart with the README command if the retained process has ended.

## Remaining work to meet completion requirements

Restore browser/computer access, run the README browser checklist with the existing genuine checkpoint, verify actual annotated-video playback/range seeking and a physical camera session, fix observed integration issues, then update this file with concrete evidence. Do not upgrade API/decoder tests into browser or camera claims. Start Docker and run build/runtime verification if Docker packaging is needed. Colab is a fallback source artifact, not an executed training claim.
