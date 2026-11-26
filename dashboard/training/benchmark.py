"""Compare evaluated checkpoints on identical images and ground-truth boxes."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .acquire import sha256
from .assess import METRIC_FLOOR, prediction_item, score
from .fit import write_json


def average_precision(items, names):
    from ultralytics.utils.metrics import ap_per_class

    thresholds = np.linspace(.5, .95, 10)
    matches, predictions, targets = [], [], []
    for item in items:
        truth, boxes = item["truth"], item["boxes"]
        targets.append(truth[:, 4])
        predictions.append(boxes[:, 4:])
        matches_for_image = np.zeros((len(boxes), len(thresholds)), dtype=bool)
        valid = truth[:, 4, None] == boxes[None, :, 5]
        for index, threshold in enumerate(thresholds):
            rows, cols = np.where(valid & (item["ious"] >= threshold))
            order = np.argsort(-item["ious"][rows, cols])
            claimed = set()
            for entry in order:
                row, col = rows[entry], cols[entry]
                if row not in claimed and not matches_for_image[col, index]:
                    matches_for_image[col, index] = True
                    claimed.add(row)
        matches.append(matches_for_image)
    conf, labels = np.concatenate(predictions).T
    _, _, _, _, _, ap, ids, *_ = ap_per_class(np.concatenate(matches), conf, labels, np.concatenate(targets))
    class_metrics = {names[class_id]: {"mAP50": float(row[0]), "mAP50_95": float(row.mean())}
                     for class_id, row in zip(ids, ap)}
    return {"mAP50": float(ap[:, 0].mean()) if len(ap) else None,
            "mAP50_95": float(ap.mean()) if len(ap) else None, "per_class": class_metrics}


def load_checkpoint(run, split):
    from ultralytics import YOLO

    lineage = json.loads((run / "lineage.json").read_text())
    checkpoint = run / lineage["checkpoint"]
    settings = json.loads((run / "frozen-settings.json").read_text())
    if lineage["status"] != "completed" or sha256(checkpoint) != settings["checkpoint_sha256"]:
        raise ValueError(f"Unverified run: {run}")
    if split == "test" and not (run / "test.json").is_file():
        raise ValueError(f"Run has no completed held-out evaluation: {run}")
    return YOLO(str(checkpoint)), settings


def remap_boxes(boxes, mapping):
    mapped = boxes.copy()
    mapped[:, 5] = [mapping.get(int(class_id), -1) for class_id in boxes[:, 5]]
    return mapped[mapped[:, 5] >= 0]


def measure(run, images, names, split, omit_unscored_truth):
    model, settings = load_checkpoint(run, split)
    mapping = {index: names.index(name) for index, name in model.names.items() if name in names}
    items = []
    for result in model.predict(
        source=str(images), stream=True, batch=8, imgsz=settings["imgsz"], conf=METRIC_FLOOR,
        iou=settings["nms_iou"], max_det=settings["max_det"], device="cpu", verbose=False,
    ):
        path = Path(result.path)
        boxes = remap_boxes(result.boxes.data.cpu().numpy(), mapping)
        item = prediction_item(path, images, result.orig_img, boxes, settings["imgsz"], sum(result.speed.values()))
        if omit_unscored_truth and any(not 0 <= class_id < len(names) for class_id in item["truth"][:, 4]):
            continue
        items.append(item)
    return model, settings, items


def summarize_cohort(items, names, settings):
    if not items:
        return None
    return {"images": len(items), **average_precision(items, names),
            "operating_point": score(items, settings["confidence"], names)}


def measure_composite(run, boundary, boundary_classes, images, names, split, omit_unscored_truth):
    from backend.inference import Detector
    from .inspect_probe import from_run

    lineage = json.loads((boundary / "lineage.json").read_text())
    contour = Detector(model_path=boundary / lineage["checkpoint"], records=boundary)
    detector = from_run(run, boundary=contour, boundary_classes=boundary_classes)
    results = []
    for path in sorted(images.glob("*.jpg")):
        image = cv2.imread(str(path))
        _, detections, latency = detector.predict(image, detector.confidence)
        boxes = np.asarray([[*row["box"], row["confidence"], names.index(row["class_name"])]
                            for row in detections if row["class_name"] in names], dtype=float).reshape(-1, 6)
        result = prediction_item(path, images, image, boxes, detector.imgsz, latency)
        if omit_unscored_truth and any(not 0 <= class_id < len(names) for class_id in result["truth"][:, 4]):
            continue
        results.append(result)
    return {"images": len(results), "model": detector.model_info(), "split": split,
            "operating_point": score(results, detector.confidence, names)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=int, help="Score this prefix of the dataset taxonomy")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--boundary", type=Path)
    parser.add_argument("--boundary-classes", nargs="+", default=["Stain"])
    args = parser.parse_args()
    import torch

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    dataset = args.dataset.resolve()
    data_yaml = dataset / "data.yaml"
    config = yaml.safe_load(data_yaml.read_text())
    all_names = list(config["names"].values())
    names = all_names[:args.classes]
    images = dataset / config[args.split]
    manifest = dataset / "manifest.jsonl"
    sources = {}
    if manifest.exists():
        with manifest.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["output"]:
                    sources[Path(row["output"]).name] = row["source"]
    report = {"dataset": str(dataset), "split": args.split, "classes": names,
              "ground_truth": "Same ground-truth boxes, or bounding extents of human contours, for both models.",
              "operating_point": "Each checkpoint uses its own threshold frozen on validation."}
    for key, run in (("baseline", args.baseline), ("candidate", args.candidate)):
        if key == "candidate" and args.candidate.resolve() == args.baseline.resolve():
            report[key] = report["baseline"]
            continue
        model, settings, items = measure(run, images, names, args.split, names != all_names)
        report[key] = {
            "checkpoint_sha256": settings["checkpoint_sha256"], "task": model.task,
            "checkpoint_classes": list(model.names.values()),
            "all": summarize_cohort(items, names, settings),
            "by_source": {source: summarize_cohort([i for i in items if sources.get(i["path"].name) == source], names, settings)
                          for source in sorted(set(sources.values())) if any(sources.get(i["path"].name) == source for i in items)},
        }
    if args.boundary:
        report["composite"] = measure_composite(args.candidate, args.boundary, args.boundary_classes, images, names,
                                               args.split, names != all_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    for key in ("baseline", "candidate"):
        row = report[key]["all"]
        print(json.dumps({"model": key, "images": row["images"], "mAP50": row["mAP50"],
                          "mAP50_95": row["mAP50_95"], **row["operating_point"]["overall"]}))
    if args.boundary:
        print(json.dumps({"model": "composite", **report["composite"]["operating_point"]["overall"]}))


if __name__ == "__main__":
    main()
