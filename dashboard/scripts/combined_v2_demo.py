"""Import and evaluate the completed Combined V2 checkpoint without training."""

import argparse
import hashlib
import json
import platform
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from backend.combined_v2 import (
    ARCHIVE_SHA, CLASSES, INITIALIZATION, MANIFEST_SHA, SETTINGS, THRESHOLDS,
    checksum, evaluation_records, load_checkpoint, read_record,
)
import backend.inference  # Establish the app's local Ultralytics settings before loading it.
from training.artifacts import write_json
from training.assess import METRIC_FLOOR, draw_report, prediction_item, score

ROOT = Path(__file__).resolve().parents[1] / "runtime/combined-v2"
ARCHIVE = ROOT / "fibervision-combined-v2.zip"
RUN = ROOT / "demo"
SPLITS = {"train": (2147, 536), "valid": (560, 147), "test": (485, 110)}


def import_checkpoint(bundle, run, checkpoint=None):
    if run.exists():
        raise FileExistsError(f"{run} already exists. Choose a new --run to preserve it.")
    run.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=run.parent) as temporary:
        staging = Path(temporary) / "checkpoint"
        staging.mkdir()
        if checkpoint:
            with ZipFile(checkpoint) as native:
                if native.testzip() is not None:
                    raise ValueError("Checkpoint archive failed its ZIP CRC check.")
            shutil.copyfile(checkpoint, staging / "best.pt")
            digest = checksum(checkpoint)
            (staging / "best.pt.sha256").write_text(f"{digest}  best.pt\n", encoding="ascii")
            digest_source = "local download; Drive-side checksum was not provided"
        else:
            with ZipFile(bundle) as archive:
                allowed = {"best.pt", "best.pt.sha256", "args.yaml", "results.csv", "completed.json"}
                names = archive.namelist()
                if not {"best.pt", "best.pt.sha256"} <= set(names) <= allowed or len(set(names)) != len(names):
                    raise ValueError("Use the original Drive bundle containing best.pt and its SHA-256.")
                for name in names:
                    with archive.open(name) as source, (staging / name).open("xb") as target:
                        shutil.copyfileobj(source, target)
            digest_source = "Drive export sidecar"
        model, digest = load_checkpoint(staging)
        history = model.ckpt["train_results"]
        epochs = history["epoch"]
        scores = history["metrics/mAP50-95(B)"]
        best_index = max(range(len(scores)), key=scores.__getitem__)
        write_json(staging / "checkpoint-verification.json", {
            "checkpoint_sha256": digest, "sha256_source": digest_source,
            "classes": list(CLASSES), "architecture": "YOLOv8s", "ultralytics": model.ckpt["version"],
            "completed_epochs": len(epochs), "best_recorded_epoch": int(epochs[best_index]),
            "checkpoint_metrics": model.ckpt.get("train_metrics"),
        })
        if not (staging / "results.csv").exists():
            import csv
            with (staging / "results.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(history)
                writer.writerows(zip(*history.values(), strict=True))
        staging.rename(run)
    print(f"Verified and imported YOLOv8s {digest} into {run}", flush=True)


def stage_split(archive, root, split):
    """Copy only the requested split from the published, hash-pinned archive."""
    if checksum(archive) != ARCHIVE_SHA:
        raise ValueError("The dataset archive differs from the published Combined V2 ZIP.")
    with ZipFile(archive) as bundle:
        manifest = bundle.read("manifest.jsonl")
        if hashlib.sha256(manifest).hexdigest() != MANIFEST_SHA:
            raise ValueError("Combined V2 manifest checksum differs.")
        rows_by_split = {name: [] for name in SPLITS}
        for entry in manifest.splitlines():
            row = json.loads(entry)
            if row["split"] in rows_by_split:
                rows_by_split[row["split"]].append(row)
        counts = {}
        for name, expected in SPLITS.items():
            rows = rows_by_split[name]
            clean = sum(row["clean"] for row in rows)
            if (len(rows), clean) != expected:
                raise ValueError(f"Unexpected Combined V2 {name} inventory.")
            instances = Counter(CLASSES[class_id] for row in rows for class_id in row["classes"])
            counts[name] = {"accepted": len(rows), "clean": clean, "instances": dict(instances)}
            if name == split:
                for row in rows:
                    for key, digest in (("output", "image_sha256"), ("label", "label_sha256")):
                        payload = bundle.read(row[key])
                        if hashlib.sha256(payload).hexdigest() != row[digest]:
                            raise ValueError(f"Source bytes differ for {row[key]}.")
                        target = root / row[key]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as stream:
                            stream.write(payload)
        data = root / "data.yaml"
        data.write_bytes(bundle.read("data.yaml"))
    return data, {"archive_sha256": ARCHIVE_SHA, "manifest_sha256": MANIFEST_SHA, "counts": counts}


def predict_split(model, images, device):
    """Measure the same batch-one, FP32 BGR path used by inspection."""
    items = []
    for path in sorted(images.iterdir()):
        with Image.open(path) as original:
            bgr = np.array(ImageOps.exif_transpose(original).convert("RGB"))[:, :, ::-1].copy()
        output, = model.predict(
            bgr, imgsz=SETTINGS["imgsz"], iou=SETTINGS["nms_iou"], max_det=SETTINGS["max_det"],
            conf=METRIC_FLOOR, device=device, verbose=False, quantize=32, agnostic_nms=False,
        )
        boxes = output.boxes.data.cpu().numpy().copy()
        item = prediction_item(path, images, bgr, boxes, SETTINGS["imgsz"], sum(output.speed.values()))
        item["forward_ms"] = output.speed["inference"]
        items.append(item)
        if len(items) % 50 == 0:
            print(f"{images.parent.name}: {len(items)} images scored", flush=True)
    return items


def native_ap(model, data, split, device, batch, temporary):
    """Use native Ultralytics AP across confidence levels with the same NMS parameters."""
    metrics = model.val(
        data=str(data), split="val" if split == "valid" else "test", imgsz=SETTINGS["imgsz"],
        conf=METRIC_FLOOR, iou=SETTINGS["nms_iou"], max_det=SETTINGS["max_det"],
        batch=batch, device=device, workers=0, quantize=32, plots=False, verbose=False,
        project=str(temporary), name="native",
    )
    box = metrics.box
    per_class = []
    for index, class_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = map(float, box.class_result(index))
        per_class.append({"class_id": int(class_id), "class_name": CLASSES[class_id],
                          "precision": p, "recall": r, "mAP50": ap50, "mAP50_95": ap})
    return {"mAP50": float(box.map50), "mAP50_95": float(box.map),
            "precision": float(box.mp), "recall": float(box.mr)}, per_class


def render_example(directory, item, threshold, evidence):
    directory.mkdir(parents=True, exist_ok=True)
    path = item["path"]
    shutil.copyfile(path, directory / ("original" + path.suffix))
    with Image.open(path) as original:
        photo = ImageOps.exif_transpose(original).convert("RGB")
    view = ImageOps.contain(photo, (420, 600))
    sx, sy = view.width / photo.width, view.height / photo.height
    panel = Image.new("RGB", (3 * view.width + 16, view.height + 30), "#161b21")
    draw = ImageDraw.Draw(panel)
    predictions = item["boxes"][item["boxes"][:, 4] >= threshold]
    for col, (title, regions, color) in enumerate((
        ("Original", [], "#ffffff"), ("Ground truth", item["truth"], "#bfe985"),
        ("Model predictions", predictions, "#ffb185"),
    )):
        left = col * (view.width + 8)
        panel.paste(view, (left, 30))
        draw.text((left + 6, 7), title, fill="white")
        for x1, y1, x2, y2, *values in regions:
            box = [left + x1 * sx, 30 + y1 * sy, left + x2 * sx, 30 + y2 * sy]
            label = CLASSES[int(values[-1])]
            if len(values) == 2:
                label += f" {values[0]:.1%}"
            draw.rectangle(box, outline=color, width=2)
            label_x = min(box[0], left + view.width - draw.textlength(label) - 3)
            draw.text((max(left, label_x), max(30, box[1] - 14)), label,
                      fill=color, stroke_width=2, stroke_fill="black")
    panel.save(directory / "prediction.png")
    write_json(directory / "evidence.json", {
        "image": path.name, "image_sha256": checksum(path), "confidence": threshold,
        "ground_truth_xyxy_class_id": item["truth"].tolist(),
        "predictions_xyxy_confidence_class_id": predictions.tolist(), **evidence,
    })


def validation_examples(run, items, threshold, errors):
    cases = {}
    by_name = {item["path"].name: item for item in items}
    # Use the same one-to-one scoring as the report, including duplicate penalties.
    for item in items:
        for row in score([item], threshold, CLASSES)["per_class"]:
            if not row["tp"]:
                continue
            name = row["class_name"]
            rank = (row["fp"] == row["fn"] == 0, row["mean_matched_iou"])
            if name not in cases or rank > cases[name][0]:
                cases[name] = (rank, item, row)
    entries = []
    for name, (_, item, row) in cases.items():
        relative = Path("demonstration-images") / name
        render_example(run / relative, item, threshold, {"match": row})
        entries.append((f"{name} match", relative))
    for name in CLASSES:
        miss = next((row for row in errors if row["kind"] == "false_negative" and row["class"] == name), None)
        if miss:
            relative = Path("validation-errors") / f"Missed {name}"
            render_example(run / relative, by_name[miss["file"]], threshold, {"error": miss})
            entries.append((f"Missed {name}", relative))
    unmatched = [row for row in errors if row["kind"] != "false_negative"]
    if unmatched:
        fp = max(unmatched, key=lambda row: (not len(by_name[row["file"]]["truth"]), row["confidence"]))
        relative = Path("validation-errors") / "False positive"
        render_example(run / relative, by_name[fp["file"]], threshold, {"error": fp})
        entries.append(("False positive", relative))
    index = [
        "# Combined V2 validation examples", "",
        f"Confidence {threshold:.0%}. A correct detection requires the same class and box IoU of at least 0.50.",
        "These images were selected from validation for demonstration. Independent measurements are in test.json.",
        "Each folder contains the original image bytes, the comparison image and the raw boxes.", "",
    ]
    index += [f"- [{label}]({relative.as_posix().replace(' ', '%20')}/prediction.png)" for label, relative in entries]
    index += [f"- No correct example at this confidence for {name}." for name in CLASSES if name not in cases]
    (run / "examples.md").write_text("\n".join(index) + "\n", encoding="utf-8")


def evaluate(run, archive, split, device, batch):
    model, digest = load_checkpoint(run)
    frozen, _, test = evaluation_records(run, digest)
    if (split == "valid" and frozen) or (split == "test" and test):
        print(f"{split} was already evaluated for this checkpoint and settings.", flush=True)
        return
    if split == "test" and not frozen:
        raise ValueError("Select and freeze confidence on validation before evaluating the independent test.")
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=run.parent) as temporary:
        root = Path(temporary)
        data, audit = stage_split(archive, root, split)
        items = predict_split(model, root / split / "images", device)
        if split == "valid":
            sweep = [{"confidence": threshold, **score(items, threshold, CLASSES)["overall"]}
                     for threshold in THRESHOLDS]
            confidence = max(sweep, key=lambda row: (row["f1"] or 0, row["confidence"]))["confidence"]
        else:
            confidence = frozen["confidence"]
        errors = []
        point = score(items, confidence, CLASSES, errors=errors)
        point["latency_ms"]["mean_forward"] = float(np.mean([item["forward_ms"] for item in items]))
        point["latency_ms"]["pipeline_fps"] = 1000 / point["latency_ms"]["mean"]
        metrics, per_class = native_ap(model, data, split, device, batch, root)
        import torch
        hardware = torch.cuda.get_device_name(int(device) if device.isdigit() else 0) if device != "cpu" else platform.processor()
        report = {
            "checkpoint_sha256": digest, "dataset_version": ARCHIVE_SHA, "images": len(items),
            "metrics": metrics, "per_class": per_class, "operating_point": point,
            "device": device, "hardware": hardware,
        }
        if split == "valid":
            completed = read_record(run / "checkpoint-verification.json")["completed_epochs"]
            write_json(run / "audit.json", audit)
            write_json(run / "lineage.json", {
                "architecture": "YOLOv8s", "initialization": INITIALIZATION,
                "checkpoint_sha256": digest, "class_names": list(CLASSES), "demo_only": True,
                "config": {"imgsz": SETTINGS["imgsz"], "device": device, "epochs": completed},
            })
            report["threshold_sweep"] = sweep
            validation_examples(run, items, confidence, errors)
            write_json(run / "validation-errors.json", {"errors": errors})
            write_json(run / "validation.json", report)
            write_json(run / "frozen-settings.json", {
                **SETTINGS, "checkpoint_sha256": digest, "dataset_version": ARCHIVE_SHA,
                "confidence": confidence, "selection": "Maximum validation micro F1, then higher confidence",
                "validation_sha256": checksum(run / "validation.json"),
            })
        else:
            report["frozen_settings_sha256"] = checksum(run / "frozen-settings.json")
            draw_report(run, report)
            write_json(run / "test.json", report)
        print(json.dumps({"confidence": confidence, **point["overall"],
                          "mAP50": metrics["mAP50"], "mAP50_95": metrics["mAP50_95"]}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("import", "validation", "test"))
    parser.add_argument("--bundle", type=Path, default=ROOT / "fibervision-combined-v2-best.zip")
    parser.add_argument("--checkpoint", type=Path, help="Import the trusted, directly downloaded native checkpoint")
    parser.add_argument("--data", type=Path, default=ARCHIVE)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--device", default="cpu", help="cpu or a single CUDA index such as 0")
    parser.add_argument("--metric-batch", type=int, default=4)
    args = parser.parse_args()
    if args.metric_batch < 1 or (args.device != "cpu" and not args.device.isdigit()):
        parser.error("Use a positive metric batch size and cpu or one CUDA index.")
    if args.phase == "import":
        import_checkpoint(args.bundle, args.run.resolve(), args.checkpoint)
    else:
        evaluate(args.run.resolve(), args.data, "valid" if args.phase == "validation" else "test",
                 args.device, args.metric_batch)


if __name__ == "__main__":
    main()
