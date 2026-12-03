"""FabriD release checks shared by export, collection, and the application."""

import hashlib
import json
import math
import os
import re
from pathlib import Path

CLASSES = ["Needle Mark", "Hole", "Stain", "Missing Yarn"]
WEIGHTS_SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
MANIFEST_SHA = "dfd30e5a8de0ad87212cffd4a048da4323e091f223d43c6e12a8c96a8dda9cce"
AUDIT_SHA = "b83792f6a183a7e77133cff92494fe3877a0b24f6cec2eeb1bb024840b905852"
EXPECTED_SPLITS = {"train": 2093, "valid": 560, "test": 485}
VERSION = "8.4.203"
EVALUATION_FILES = ("audit.json", "validation.json", "frozen-settings.json", "test.json", "test-errors.json")
CALIBRATION_FILES = EVALUATION_FILES[:3]
RECOVERY_FILES = ("best.pt", "resume.pt", "results.csv", "dataset-receipt.json")
SYNC_FILES = (*RECOVERY_FILES, "checkpoint.json", "backbone-update.json")


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def snapshot_dir(root, marker=None):
    marker = marker if marker is not None else read_json(root / "checkpoint.json")
    epoch = marker["epoch"]
    if type(epoch) is not int or not 0 <= epoch < 100:
        raise ValueError("Recovery epoch is outside the audited training schedule.")
    return root / "epochs" / f"{epoch:03d}"


def snapshot_files(marker):
    files = marker["files"]
    if (set(files) not in (set(RECOVERY_FILES), {*RECOVERY_FILES, "backbone-update.json"})
            or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in files.values())):
        raise ValueError("Invalid checkpoint file manifest.")
    return files


def pinned_snapshot_marker(root, digest):
    if not re.fullmatch(r"[0-9a-f]{64}", digest or ""):
        raise ValueError("Recovery requires an explicitly approved marker SHA-256.")
    for path in (root / "checkpoint.json", *sorted((root / "epochs").glob("[0-9][0-9][0-9]/checkpoint.json"))):
        if path.is_file() and file_hash(path) == digest:
            marker = read_json(path)
            if path.parent == root or path.parent == snapshot_dir(root, marker):
                return path
    raise ValueError("No checkpoint marker matches the explicitly approved digest.")


def verify_model(path):
    from ultralytics import YOLO
    try:
        model = YOLO(str(path), task="detect")
        network = model.model
        dimensions = network.model[0].conv.weight.shape
        modules = "Conv Conv C2f Conv C2f Conv C2f Conv C2f SPPF Upsample Concat C2f Upsample Concat C2f Conv Concat C2f Conv Concat C2f Detect".split()
        if (network.task != "detect" or dict(model.names) != dict(enumerate(CLASSES))
                or network.model[-1].nc != len(CLASSES) or network.stride.tolist() != [8, 16, 32]
                or tuple(dimensions) != (32, 3, 3, 3)
                or [type(module).__name__ for module in network.model] != modules
                or sum(parameter.numel() for parameter in network.parameters()) != 11_137_148):
            raise ValueError("Checkpoint is not the audited four-class YOLOv8s detector.")
        return model
    except Exception as error:
        raise ValueError(f"Could not verify YOLOv8s checkpoint {path}: {error}") from error


def read_resume(path, *, epoch=None, amp=False, require_learning=False):
    import torch
    from .fabrid_precision import verify_precision

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        optimizer = checkpoint.get("optimizer") or {}
        args = checkpoint.get("train_args") or {}
        if (checkpoint.get("epoch", -1) < 0 or (epoch is not None and checkpoint["epoch"] != epoch)
                or not optimizer.get("state") or not optimizer.get("param_groups")
                or checkpoint.get("ema") is None or dict(checkpoint["ema"].names) != dict(enumerate(CLASSES))
                or checkpoint.get("version") != VERSION or args.get("optimizer") != "AdamW"
                or args.get("freeze") != 0):
            raise ValueError("Checkpoint lacks the expected training state.")
        verify_precision(args, checkpoint.get("scaler"), amp)
        tensors = (value for state in optimizer["state"].values() for value in state.values()
                   if isinstance(value, torch.Tensor))
        if any(not torch.isfinite(value).all() for value in tensors):
            raise ValueError("Checkpoint contains nonfinite optimizer state.")
        if require_learning and not any(float(state.get("step", 0)) > 0 for state in optimizer["state"].values()):
            raise ValueError("Checkpoint has zero successful AdamW steps.")
        return checkpoint
    except Exception as error:
        raise ValueError(f"Invalid recovery checkpoint {path}: {error}") from error


def deployment_scope(lineage, audit):
    if lineage["mode"] != "full":
        return False
    from .fabrid_train import FIT_SETTINGS

    settings = {**FIT_SETTINGS, "epochs": 100, "amp": True}
    if (audit["dataset_version"] != MANIFEST_SHA or lineage["audit_sha256"] != AUDIT_SHA
            or {key: row["accepted"] for key, row in audit["counts"].items()} != EXPECTED_SPLITS
            or any(lineage["config"].get(key) != value for key, value in settings.items())):
        raise ValueError("Full release evaluation did not use the pinned FabriD data and baseline configuration.")
    return True


def performance_assessment(test, policy):
    """Assess the frozen operating point on the held-out split."""
    limits = policy["limits"]
    minimums = ("precision", "recall", "mAP50", "thin_recall")
    if (policy.get("schema_version") != 1 or policy.get("status") not in {"proposed", "approved"}
            or type(policy.get("policy_id")) is not str or not policy["policy_id"].strip()
            or set(limits) != {*minimums, "per_class_recall", "max_clean_false_positive_rate"}
            or set(limits["per_class_recall"]) != set(CLASSES)):
        raise ValueError("Invalid FabriD performance policy.")
    operating = test["operating_point"]
    matrix = operating["confusion_matrix"]
    clean, false_alarms = operating["image_level"]["confusion_matrix"][0]
    thin = operating["cohorts"]["thin"]

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    def unit(value):
        return type(value) in (int, float) and 0 <= value <= 1

    counts = [x for row in matrix for x in row] + [clean, false_alarms, thin["matched"], thin["instances"]]
    if any(type(x) is not int or x < 0 for x in counts) or thin["matched"] > thin["instances"]:
        raise ValueError("Invalid held-out operating-point counts.")
    tp = sum(matrix[i][i] for i in range(len(CLASSES)))
    measured = {
        "precision": ratio(tp, sum(sum(row[:-1]) for row in matrix)),
        "recall": ratio(tp, sum(map(sum, matrix[:-1]))),
        "mAP50": test["metrics"]["mAP50"],
        "thin_recall": ratio(thin["matched"], thin["instances"]),
        "clean_false_positive_rate": ratio(false_alarms, clean + false_alarms),
    }
    floors = {name: limits[name] for name in minimums}
    for i, name in enumerate(CLASSES):
        key = f"recall/{name}"
        measured[key] = ratio(matrix[i][i], sum(matrix[i]))
        floors[key] = limits["per_class_recall"][name]
    ceiling = limits["max_clean_false_positive_rate"]
    if not all(unit(value) for value in (*floors.values(), ceiling)):
        raise ValueError("Performance thresholds must be numeric values in [0, 1].")
    failed = [key for key, floor in floors.items() if not unit(measured[key]) or measured[key] < floor]
    false_positive = measured["clean_false_positive_rate"]
    if not unit(false_positive) or false_positive > ceiling:
        failed.append("clean_false_positive_rate")
    return {"policy_id": policy["policy_id"], "policy_status": policy["status"],
            "observed": measured, "failed": failed, "passed": not failed,
            "approved_to_deploy": policy["status"] == "approved" and not failed}


def verify_release(directory, *, require_ready=False, model_path=None, policy=None):
    """Compute the release state from artifacts, never from a claimed status string."""
    lineage = read_json(directory / "lineage.json")
    mode = lineage.get("mode")
    if (lineage.get("status") != "completed" or mode not in {"full", "smoke", "fixture"}
            or lineage.get("architecture") != "yolov8s" or lineage.get("task") != "detect"
            or lineage.get("class_names") != CLASSES or lineage.get("initial_checkpoint_sha256") != WEIGHTS_SHA):
        raise ValueError("Invalid FabriD training lineage.")
    model_path = model_path or directory / lineage["checkpoint"]
    if model_path.resolve() != (directory / "weights/best.pt").resolve():
        raise ValueError("Expected weights/best.pt inside the audited release.")
    if file_hash(model_path) != lineage["checkpoint_sha256"]:
        raise ValueError("Best checkpoint does not match training lineage.")
    model = verify_model(model_path)
    if mode == "smoke" and lineage.get("cuda_evidence"):
        latest = directory / "weights/last.pt"
        if file_hash(latest) != lineage["resume_sha256"]:
            raise ValueError("Latest checkpoint does not match the GPU release.")
        read_resume(latest, epoch=lineage["epoch"], amp=lineage["amp"], require_learning=True)
    state = "CHECKPOINT_VERIFIED"
    present = [name for name in EVALUATION_FILES if (directory / name).is_file()]
    if present:
        if len(present) != len(EVALUATION_FILES) or mode == "smoke":
            raise ValueError("Incomplete or unexpected release evaluation evidence.")
        if lineage.get("evaluation_sha256") != {
                name: file_hash(directory / name) for name in EVALUATION_FILES}:
            raise ValueError("Evaluation files do not match the release lineage.")
        audit, validation, frozen, test, errors = [read_json(directory / name) for name in EVALUATION_FILES]
        frozen_digest = file_hash(directory / "frozen-settings.json")
        if (file_hash(directory / "audit.json") != lineage["audit_sha256"]
                or audit["dataset_version"] != lineage["dataset_version"]
                or audit["manifest_sha256"] != lineage["dataset_version"]
                or audit["class_names"] != CLASSES or frozen["photo_detail"] is not False
                or frozen["checkpoint_sha256"] != lineage["checkpoint_sha256"]
                or frozen["dataset_version"] != lineage["dataset_version"]
                or not 0 < frozen["confidence"] <= 1 or not 0 < frozen["nms_iou"] < 1
                or frozen["imgsz"] != lineage["config"]["imgsz"] or frozen["max_det"] < 1):
            raise ValueError("Evaluation settings do not match the training lineage.")
        for split, key, report in (("validation", "valid", validation), ("test", "test", test)):
            metrics = report["metrics"]
            cohort = report["operating_point"]["cohorts"]
            operating = report["operating_point"]
            matrix = operating["confusion_matrix"]
            if (report["split"] != split or report["checkpoint_sha256"] != lineage["checkpoint_sha256"]
                    or report["dataset_version"] != lineage["dataset_version"]
                    or report["training_dataset_version"] != lineage["dataset_version"]
                    or report["settings"] != frozen or report["frozen_settings_sha256"] != frozen_digest
                    or report["images"] != audit["counts"][key]["accepted"] or report["images"] < 1
                    or [(r["class_id"], r["class_name"]) for r in report["per_class"]] != list(enumerate(CLASSES))
                    or operating["confidence"] != frozen["confidence"]
                    or len(matrix) != len(CLASSES) + 1
                    or any(len(row) != len(CLASSES) + 1 for row in matrix)
                    or not all(0 <= metrics[k] <= 1 and math.isfinite(metrics[k])
                               for k in ("precision", "recall", "mAP50", "mAP50_95", "mAP75"))
                    or any(not 0 <= cohort[k]["matched"] <= cohort[k]["instances"] for k in ("thin", "small"))):
                raise ValueError(f"Invalid {split} release evaluation evidence.")
        scores = validation["threshold_selection"]
        chosen = max(scores, key=lambda key: (scores[key]["f1"] or 0, float(key)))
        if (float(chosen) != frozen["confidence"] or errors["confidence"] != frozen["confidence"]
                or errors["matching_iou"] != test["operating_point"]["matching_iou"]
                or not isinstance(errors["records"], list)):
            raise ValueError("Operating threshold must come from validation calibration.")
        state = "EVALUATED"
        if deployment_scope(lineage, audit):
            from .learning_evidence import valid_optimizer_evidence

            proof = directory / "backbone-update.json"
            if proof.is_file() and valid_optimizer_evidence(read_json(proof)):
                latest = directory / "weights/last.pt"
                if file_hash(latest) != lineage["resume_sha256"]:
                    raise ValueError("Latest checkpoint does not match the evaluated release.")
                checkpoint = read_resume(latest, epoch=lineage["epoch"], amp=lineage["amp"], require_learning=True)
                if checkpoint["train_args"] != lineage["config"]:
                    raise ValueError("Latest checkpoint configuration differs from the evaluated release.")
                if policy is None and require_ready and os.getenv("FV_ACCEPTANCE_POLICY"):
                    policy = read_json(Path(os.environ["FV_ACCEPTANCE_POLICY"]))
                if policy is not None and performance_assessment(test, policy)["approved_to_deploy"]:
                    state = "DEPLOYMENT_READY"
    if require_ready and state != "DEPLOYMENT_READY":
        raise ValueError(f"Release requires deployment-ready evidence (found {state}).")
    return state, model, lineage


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("--policy", type=Path)
    args = parser.parse_args()
    policy = read_json(args.policy) if args.policy else None
    state, _, _ = verify_release(args.release, policy=policy)
    report = {"state": state}
    if policy is not None and state in {"EVALUATED", "DEPLOYMENT_READY"}:
        report["performance"] = performance_assessment(read_json(args.release / "test.json"), policy)
    print(json.dumps(report, indent=2))
