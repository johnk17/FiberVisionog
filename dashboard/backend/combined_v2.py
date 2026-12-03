"""Checkpoint and evaluation checks for the local Combined V2 demonstration."""

import hashlib
import json
import math
import re

CLASSES = ("Needle Mark", "Hole", "Stain", "Missing Yarn")
ARCHIVE_SHA = "165b96cd24564347ee87604236eb31be288aa19355d9a079259b38a2209e5da8"
MANIFEST_SHA = "d45c0d5a4ee43dbec56574bf78e73c43bbfebf1cfc28f824078f5fb9a2b9735e"
THRESHOLDS = (.10, .15, .20, .25, .30, .40, .50)
SETTINGS = {"imgsz": 960, "nms_iou": .70, "max_det": 300, "matching_iou": .50, "photo_detail": False}
PROVISIONAL_CONFIDENCE = .25
INITIALIZATION = "Full fine-tuning from COCO-pretrained YOLOv8s"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_record(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(run):
    """Verify the recorded file digest and check its native model metadata."""
    path = run / "best.pt"
    marker = run / "best.pt.sha256"
    if not path.is_file() or not marker.is_file():
        raise FileNotFoundError("Import the Combined V2 checkpoint before starting demonstration mode.")
    digest = checksum(path)
    if not re.fullmatch(rf"{digest}  best\.pt\s*", marker.read_text(encoding="ascii")):
        raise ValueError("Combined V2 best.pt differs from its recorded SHA-256.")
    completion = run / "completed.json"
    if completion.is_file() and read_record(completion).get("best_sha256") != digest:
        raise ValueError("Combined V2 best.pt differs from the completed training record.")

    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel

    torch.set_num_threads(4)
    model = YOLO(str(path))
    if model.task != "detect" or model.names != dict(enumerate(CLASSES)):
        raise ValueError("Combined V2 detection task or class ID mapping differs.")
    reference = DetectionModel("yolov8s.yaml", nc=len(CLASSES), verbose=False)
    actual_layers = [type(layer) for layer in model.model.model]
    expected_layers = [type(layer) for layer in reference.model]
    actual_shapes = {key: value.shape for key, value in model.model.state_dict().items()}
    expected_shapes = {key: value.shape for key, value in reference.state_dict().items()}
    if actual_layers != expected_layers or actual_shapes != expected_shapes:
        raise ValueError("Combined V2 weights do not match the four-class YOLOv8s architecture.")
    args = model.ckpt.get("train_args", {})
    history = model.ckpt.get("train_results") or {}
    if (args.get("imgsz") != SETTINGS["imgsz"] or args.get("optimizer") != "AdamW"
            or args.get("amp") is not False or args.get("freeze") != 0
            or args.get("pretrained") is not True
            or args.get("name") != "combined-v2-yolov8s-fp32"
            or not history.get("metrics/mAP50-95(B)")):
        raise ValueError("Combined V2 is missing the expected native FP32 full fine-tuning evidence.")
    saved_ap = model.ckpt.get("train_metrics", {}).get("metrics/mAP50-95(B)", -1)
    if not math.isclose(saved_ap, max(history["metrics/mAP50-95(B)"]), abs_tol=5.1e-6):
        raise ValueError("Combined V2 checkpoint validation AP does not match the run's best epoch.")
    return model, digest


def evaluation_records(run, digest):
    """Load evaluation records bound to the verified model and validation lock."""
    lock = run / "frozen-settings.json"
    test_path = run / "test.json"
    if not lock.is_file():
        if test_path.exists():
            raise ValueError("Combined V2 test results require the validation settings lock.")
        return None, None, None
    frozen = read_record(lock)
    validation_path = run / "validation.json"
    validation = read_record(validation_path)
    if (frozen.get("checkpoint_sha256") != digest or frozen.get("dataset_version") != ARCHIVE_SHA
            or frozen.get("confidence") not in THRESHOLDS
            or any(frozen.get(key) != value for key, value in SETTINGS.items())
            or frozen.get("validation_sha256") != checksum(validation_path)
            or validation.get("checkpoint_sha256") != digest
            or validation.get("dataset_version") != ARCHIVE_SHA
            or validation.get("images") != 560
            or validation["operating_point"]["confidence"] != frozen["confidence"]):
        raise ValueError("Combined V2 validation records do not match the checkpoint and settings.")
    test = read_record(test_path) if test_path.is_file() else None
    if test is not None and (test.get("checkpoint_sha256") != digest
            or test.get("dataset_version") != ARCHIVE_SHA or test.get("images") != 485
            or test.get("frozen_settings_sha256") != checksum(lock)
            or test["operating_point"]["confidence"] != frozen["confidence"]):
        raise ValueError("Combined V2 test results do not match the frozen validation settings.")
    return frozen, validation, test
