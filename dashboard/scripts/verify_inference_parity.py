"""Compare a verified release's direct YOLO output with its local application."""

import argparse
import json
import os
import time
from pathlib import Path

import av
import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageOps

from scripts.verify_release import video_fixture
from training.fit import write_json


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").raise_for_status().json()
        if job["state"] in {"completed", "cancelled", "failed"}:
            return job
        time.sleep(.07)
    raise TimeoutError(f"Inspection did not finish: {job_id}")


def submit(client, name, contents, kind):
    response = client.post("/api/inspect", files={"file": (name, contents)}, data={"kind": kind})
    return wait_for_job(client, response.raise_for_status().json()["id"])


def detections(rows):
    return np.asarray([[*row["box"], row["confidence"], row["class_id"]] for row in rows]).reshape(-1, 6)


def compare(rows, expected, decimals):
    observed = detections(rows)
    return observed.shape == expected.shape and np.allclose(observed, expected, atol=decimals, rtol=0)


def run(checkpoint, records, photos, output, *, combined_v2_demo=False):
    output.mkdir(parents=True)
    os.environ.update(FV_MODEL=str(checkpoint), FV_RECORDS=str(records), FV_STORAGE=str(output / "storage"),
                      FV_DATABASE_URL=f"sqlite:///{(output / 'verification.db').as_posix()}", FV_DEVICE="cpu")
    if combined_v2_demo:
        if checkpoint != records / "best.pt":
            raise ValueError("Use the imported Combined V2 best.pt.")
        os.environ["FV_COMBINED_V2_DEMO"] = str(records)
    else:
        os.environ.pop("FV_COMBINED_V2_DEMO", None)
    from backend.main import app
    from ultralytics import YOLO

    settings = json.loads((records / "frozen-settings.json").read_text(encoding="utf-8"))
    if settings.get("photo_detail", True):
        raise ValueError("Select a frozen full-frame release for direct inference parity.")
    config = dict(conf=settings["confidence"], iou=settings["nms_iou"], max_det=settings["max_det"],
                  imgsz=settings["imgsz"], device="cpu", verbose=False)
    if combined_v2_demo:
        config["quantize"] = 32
        config["conf"] = float(np.nextafter(np.float32(config["conf"]), np.float32(-np.inf)))
    direct = YOLO(str(checkpoint))

    def predict(image):
        return direct.predict(image, **config)[0].boxes.data.cpu().numpy()

    report = {"checkpoint_sha256": settings["checkpoint_sha256"], "photo": [], "configuration": config}
    with TestClient(app) as client:
        status = client.get("/api/status").raise_for_status().json()
        assert status["model_ready"], status
        assert status["checkpoint_sha256"] == settings["checkpoint_sha256"]
        if combined_v2_demo:
            from backend.combined_v2 import CLASSES
            assert status["experimental"] and status["validation_selected"] and status["imgsz"] == 960
            assert status["classes"] == list(CLASSES) and not status["clean_assessment_available"]
        assert client.get("/").raise_for_status().headers["content-type"].startswith("text/html")
        assert client.get("/api/evaluation").raise_for_status().json()["test"]
        if combined_v2_demo:
            client.get("/api/model/report").raise_for_status()
        for path in photos:
            with Image.open(path) as source:
                image = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))[:, :, ::-1].copy()
            expected = predict(image)
            job = submit(client, path.name, path.read_bytes(), "photo")
            assert job["state"] == "completed", job
            result = job["result"]
            for kind in ("image", "preview", "json", "csv"):
                client.get(f"/api/jobs/{job['id']}/files/{kind}").raise_for_status()
            assert bool(result["message"]) == (not result["detections"])
            assert (result["height"], result["width"]) == image.shape[:2]
            assert all(status["classes"][row["class_id"]] == row["class_name"] for row in result["detections"])
            if combined_v2_demo:
                assert result["assessment"]["status"] == "review" and result["assessment"]["grade"] is None
                assert all(0 <= row["box"][0] < row["box"][2] <= result["width"]
                           and 0 <= row["box"][1] < row["box"][3] <= result["height"]
                           and settings["confidence"] - 1e-7 <= row["confidence"] <= 1
                           for row in result["detections"])
            filename = f"{path.parent.name}/{path.name}" if combined_v2_demo else path.name
            report["photo"].append({"filename": filename, "native_boxes": len(expected),
                                    "application_boxes": len(result["detections"]),
                                    "exact_rows_within_1e-5": compare(result["detections"], expected, 1e-5)})
        invalid = submit(client, "invalid.jpg", b"invalid image", "photo")
        assert invalid["state"] == "failed" and "could not be decoded" in invalid["error"], invalid
        report["invalid_photo"] = invalid["error"]
        video, yuv = output / "fixture.mp4", output / "fixture.y4m"
        photo_for_video = next((photo for photo, item in zip(photos, report["photo"]) if item["native_boxes"]), photos[0])
        video_fixture(photo_for_video, video, yuv)
        with av.open(str(video)) as container:
            first_frame = next(container.decode(video=0)).to_ndarray(format="bgr24")
        expected_video = predict(first_frame)
        video_job = submit(client, video.name, video.read_bytes(), "video")
        assert video_job["state"] == "completed", video_job
        frames = client.get(f"/api/jobs/{video_job['id']}/frames").raise_for_status().json()
        client.get(f"/api/jobs/{video_job['id']}/files/video").raise_for_status()
        report["video"] = {"frames": frames["total"], "native_first_frame_boxes": len(expected_video),
                           "first_frame_matches_direct": compare(frames["frames"][0]["detections"], expected_video, .011)}
        frame_bytes = cv2.imencode(".jpg", first_frame)[1].tobytes()
        expected_camera = predict(cv2.imdecode(np.frombuffer(frame_bytes, np.uint8), cv2.IMREAD_COLOR))
        with client.websocket_connect("/api/camera", headers={"origin": "http://127.0.0.1:5173"}) as camera:
            ready = camera.receive_json()
            assert ready["type"] == "ready"
            camera.send_bytes(frame_bytes)
            frame = camera.receive_json()
            assert frame["type"] == "frame", frame
            camera.send_text("stop")
        assert wait_for_job(client, ready["job_id"])["state"] == "cancelled"
        report["camera"] = {"software_fixture": True, "received": frame["counters"]["received"],
                            "native_boxes": len(expected_camera),
                            "frame_matches_direct": compare(frame["detections"], expected_camera, .011)}
    write_json(output / "parity.json", report)
    if combined_v2_demo:
        write_json(output / "release-verification.json", {
            "checkpoint": settings["checkpoint_sha256"], "confidence": settings["confidence"],
            "browser_fixtures": {"photo": str(photo_for_video), "video": str(video), "webcam": str(yuv)},
        })
    print(json.dumps(report, indent=2))
    if (not all(photo["exact_rows_within_1e-5"] for photo in report["photo"])
            or not report["video"]["first_frame_matches_direct"] or not report["camera"]["frame_matches_direct"]):
        raise AssertionError("Application and direct inference differ. See parity.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--photos", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--combined-v2-demo", action="store_true")
    args = parser.parse_args()
    run(args.checkpoint.resolve(), args.records.resolve(), args.photos, args.output.resolve(),
        combined_v2_demo=args.combined_v2_demo)


if __name__ == "__main__":
    main()
