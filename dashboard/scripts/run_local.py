"""Serve an evaluated local model run with the existing inspection database."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
from backend.provenance import has_training_origin

ROOT = Path(__file__).resolve().parents[1]


def resolve_run(path):
    run = path.resolve()
    lineage = json.loads((run/"lineage.json").read_text(encoding="utf-8"))
    if lineage.get("status") != "completed":
        raise ValueError("Choose an evaluated training run.")
    if not has_training_origin(lineage):
        raise ValueError("Choose an evaluated run with a recorded training origin.")
    checkpoint = (run/lineage["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(run) or not checkpoint.is_file():
        raise ValueError("The checkpoint is missing from the selected run.")
    for filename in ("validation.json", "test.json", "frozen-settings.json"):
        if not (run/filename).is_file():
            raise ValueError(f"Missing {filename} in the selected run.")
    if lineage.get("mode") in {"full", "fixture", "smoke"}:
        from training.fabrid_release import verify_release
        verify_release(run, require_ready=True)
    return run, checkpoint, lineage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=ROOT/"runtime/fabricvision.db")
    parser.add_argument("--storage", type=Path, default=ROOT/"runtime/storage")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--boundary-run", type=Path)
    parser.add_argument("--boundary-classes", nargs="+")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if bool(args.boundary_run) != bool(args.boundary_classes):
        parser.error("--boundary-run and --boundary-classes must be provided together")
    run, checkpoint, lineage = resolve_run(args.run)
    database = args.database.resolve()
    database.parent.mkdir(parents=True,exist_ok=True)
    environment = {
        **os.environ, "FV_MODEL":str(checkpoint), "FV_RECORDS":str(run),
        "FV_DATABASE_URL":f"sqlite:///{database.as_posix()}",
        "FV_STORAGE":str(args.storage.resolve()), "FV_DEVICE":args.device, "FV_PORT":str(args.port),
        "PYTHONIOENCODING":"utf-8",
    }
    for key in ("FV_BOUNDARY_MODEL", "FV_BOUNDARY_RECORDS", "FV_BOUNDARY_CLASSES"):
        environment.pop(key, None)
    environment.pop("FV_RELEASE", None)
    environment.pop("FV_COMBINED_V2_DEMO", None)
    boundary_lineage = None
    if args.boundary_run:
        boundary, boundary_checkpoint, boundary_lineage = resolve_run(args.boundary_run)
        environment.update(FV_BOUNDARY_MODEL=str(boundary_checkpoint), FV_BOUNDARY_RECORDS=str(boundary),
                           FV_BOUNDARY_CLASSES=",".join(args.boundary_classes))
    command = [
        sys.executable,"-m","uvicorn","backend.main:app","--host","127.0.0.1","--port",str(args.port),
        "--workers","1","--ws-max-size","4194304","--ws-max-queue","1","--limit-concurrency","16",
    ]
    if not args.background:
        raise SystemExit(subprocess.call(command,cwd=ROOT,env=environment))
    windows_flags = (subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP) if os.name == "nt" else 0
    service = "server" if args.port == 8000 else f"server-{args.port}"
    with (run/f"{service}.stdout.log").open("wb") as stdout, (run/f"{service}.stderr.log").open("wb") as stderr:
        process = subprocess.Popen(command,cwd=ROOT,env=environment,stdin=subprocess.DEVNULL,stdout=stdout,
                                   stderr=stderr,creationflags=windows_flags,start_new_session=os.name!="nt")
    (run/f"{service}.pid").write_text(str(process.pid),encoding="ascii")
    deadline = time.monotonic()+40
    with httpx.Client(base_url=f"http://127.0.0.1:{args.port}",trust_env=False,timeout=2) as client:
        while time.monotonic()<deadline:
            if process.poll() is not None:
                break
            try:
                status = client.get("/api/status").raise_for_status().json()
            except httpx.HTTPError:
                time.sleep(.5)
                continue
            if status["model_ready"] and status["checkpoint_sha256"]==lineage["checkpoint_sha256"]:
                if boundary_lineage and status.get("boundary",{}).get("checkpoint_sha256") != boundary_lineage["checkpoint_sha256"]:
                    process.terminate()
                    raise RuntimeError("The selected segmentation checkpoint did not start.")
                (run/f"{service}.pid").write_text(str(status["server_pid"]),encoding="ascii")
                print(json.dumps(status,indent=2))
                return
            process.terminate()
            raise RuntimeError(f"Unexpected model status: {status}")
    if process.poll() is None:
        process.terminate()
    raise RuntimeError((run/f"{service}.stderr.log").read_text(errors="replace")[-4000:])


if __name__ == "__main__":
    main()
