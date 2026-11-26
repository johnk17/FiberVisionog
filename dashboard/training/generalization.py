"""Compare evaluated detector checkpoints on an identical fabric holdout and external photos."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from .acquire import sha256
from .assess import METRIC_FLOOR, prediction_item, predictions, score
from .fit import write_json


def manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(items, confidence, names):
    metrics = score(items, confidence, names)
    return {"images": len(items), **metrics}


def sideways_predictions(model, paths, images, settings, device):
    items = []
    for path in paths:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unable to decode holdout image: {path}")
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        result = model.predict(rotated, conf=METRIC_FLOOR, imgsz=settings["imgsz"], iou=settings["nms_iou"],
                               max_det=settings["max_det"], device=device, verbose=False)[0]
        boxes = result.boxes.data.cpu().numpy().copy()
        height = image.shape[0]
        boxes[:, :4] = np.column_stack((boxes[:, 1], height - boxes[:, 2], boxes[:, 3], height - boxes[:, 0]))
        items.append(prediction_item(path, images, image, boxes, settings["imgsz"], sum(result.speed.values())))
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photo", nargs=2, metavar=("NAME", "PATH"), action="append", default=[])
    parser.add_argument("--garment-probe", type=Path, help="Labeled probe root from training.import_garment_holdout")
    parser.add_argument("--rotation-check", action="store_true", help="Also measure the StitchingNet cohort rotated 90 degrees")
    parser.add_argument("--stitching-groups", type=Path, help="Use the importer's groups.csv to report results by sewing subtype")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Choose a new path for the generalization report.")
    if (args.photo or args.garment_probe) and args.split != "test":
        raise ValueError("External probes are only used after validation is frozen.")

    from backend.inference import Detector
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    SETTINGS.update({"sync": False})

    data = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(data["path"])
    split = "val" if args.split == "valid" else args.split
    images = root / data[split]
    rows = [row for row in manifest(root / "manifest.jsonl") if row["split"] == args.split and row["output"]]
    by_name = {Path(row["output"]).name: row for row in rows}
    subtypes = {}
    if args.stitching_groups:
        with args.stitching_groups.open(newline="", encoding="utf-8") as stream:
            subtypes = {row["image"]: row["subtype"] for row in csv.DictReader(stream)}
    names = list(data["names"].values())
    photos = [(name, Path(path), sha256(Path(path))) for name, path in args.photo]
    if len(photos) != len({name for name, _, _ in photos}):
        raise ValueError("External photo names must be unique.")
    garment_images = args.garment_probe.resolve() / "images" if args.garment_probe else None
    external_digests = {digest for _, _, digest in photos}
    if garment_images:
        garment_paths = sorted(garment_images.glob("*.jpg"))
        if not garment_paths:
            raise ValueError("The garment probe requires labeled JPEG images.")
        external_digests.update(sha256(path) for path in garment_paths)
    reports = []

    for run_index, run in enumerate(args.runs, 1):
        lineage = json.loads((run / "lineage.json").read_text(encoding="utf-8"))
        settings = json.loads((run / "frozen-settings.json").read_text(encoding="utf-8"))
        checkpoint = run / lineage["checkpoint"]
        checkpoint_digest = sha256(checkpoint)
        if lineage["status"] != "completed" or checkpoint_digest != lineage["checkpoint_sha256"] or checkpoint_digest != settings["checkpoint_sha256"]:
            raise ValueError(f"Unverified checkpoint or operating point for {run}")
        training_rows = manifest(Path(lineage["config"]["data"]).parent / "manifest.jsonl")
        train_pixels = {row["pixel_hash"] for row in training_rows if row["split"] == "train" and row["output"]}
        if train_pixels & {row["pixel_hash"] for row in rows}:
            raise ValueError(f"Shared {args.split} images overlap training for {run}")
        if external_digests & {row["digest"] for row in training_rows}:
            raise ValueError(f"An external probe is present in the dataset for {run}")

        model = YOLO(str(checkpoint))
        if list(model.names.values()) != names:
            raise ValueError(f"Class map differs for {run}")
        standard = model.val(data=str(args.data.resolve()), split=split, imgsz=settings["imgsz"],
                             batch=8, device=args.device, workers=0, conf=.001, iou=settings["nms_iou"],
                             max_det=settings["max_det"], plots=False, verbose=False,
                             project=str(run.resolve() / "metrics"), name=f"generalization-{split}")
        items = predictions(model, images, settings, args.device)
        if {item["path"].name for item in items} != by_name.keys() or len(items) != len(rows):
            raise ValueError("Prediction image set differs from the recorded holdout.")
        cohorts = defaultdict(list)
        for item in items:
            row = by_name[item["path"].name]
            cohort = "stitchingnet" if row["source"] == "stitchingnet" else "original_sources"
            cohorts[cohort].append(item)
            if cohort == "stitchingnet":
                cohorts[row["group"]].append(item)
                if subtypes:
                    cohorts[subtypes[Path(row["path"]).name]].append(item)
        if garment_images:
            cohorts["external_garment_sewing_error"] = predictions(model, garment_images, settings, args.device)
        if args.rotation_check:
            seam_paths = [item["path"] for item in cohorts["stitchingnet"]]
            if not seam_paths:
                raise ValueError("The rotation check requires a StitchingNet holdout cohort.")
            cohorts["stitchingnet_rotated_90"] = sideways_predictions(model, seam_paths, images, settings, args.device)

        photo_results = {}
        if photos:
            detector = Detector(model_path=checkpoint, records=run, device=args.device)
            detector.load()
            if detector.checkpoint != checkpoint_digest:
                raise RuntimeError(detector.error)
        for photo_index, (name, path, digest) in enumerate(photos, 1):
            image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Unable to decode external photo: {name}")
            annotated, detections, elapsed, clear = detector.predict_photo(image, detector.confidence)
            artifact = args.output.parent / f"{args.output.stem}-photos" / f"run-{run_index}-photo-{photo_index}.jpg"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            encoded, jpeg = cv2.imencode(".jpg", annotated)
            if not encoded:
                raise ValueError(f"Unable to encode annotation preview: {name}")
            artifact.write_bytes(jpeg.tobytes())
            photo_results[name] = {
                "image_sha256": digest, "detections": detections, "inference_ms": elapsed,
                "clearance": clear, "annotation": artifact.relative_to(args.output.parent).as_posix(),
            }

        report = {
            "run": str(run), "checkpoint_sha256": checkpoint_digest,
            "confidence": settings["confidence"], "mAP50": float(standard.box.map50),
            "mAP50_95": float(standard.box.map),
            "per_class_ap50": {names[int(cls)]: float(ap) for cls, ap in zip(standard.box.ap_class_index, standard.box.ap50)},
            "cohorts": {cohort: summarize(samples, settings["confidence"], names) for cohort, samples in sorted(cohorts.items())},
            "external_photo_inspection": photo_results,
        }
        reports.append(report)
        print(json.dumps({"run": report["run"], "confidence": report["confidence"], "mAP50": report["mAP50"],
                          "mAP50_95": report["mAP50_95"], "per_class_ap50": report["per_class_ap50"],
                          "cohorts": {name: {"images": value["images"], "f1": value["overall"]["f1"],
                                             "thread": next(row for row in value["per_class"] if row["class_name"] == "ThreadError")}
                                      for name, value in report["cohorts"].items()}, "photos": photo_results}), flush=True)

    write_json(args.output, {"split": args.split, "holdout_data_sha256": sha256(args.data), "reports": reports})


if __name__ == "__main__":
    main()
