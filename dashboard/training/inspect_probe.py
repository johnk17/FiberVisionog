"""Save side-by-side model predictions and localize the reported stain against its reviewed region."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from backend.geometry import contour_arrays
from backend.inference import Detector
from .acquire import sha256
from .assess import pairwise_iou
from .fit import write_json


def from_run(run, **kwargs):
    lineage = json.loads((run / "lineage.json").read_text(encoding="utf-8"))
    model = Detector(model_path=run / lineage["checkpoint"], records=run, **kwargs)
    model.load()
    if model.error:
        raise RuntimeError(model.error)
    return model


def measure(image, detections, target):
    boxes = np.asarray([row["box"] for row in detections], dtype=float).reshape(-1, 4)
    extent = np.asarray([*target.min(axis=0), *target.max(axis=0)])[None, :]
    expected = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(expected, [target], 1)
    for detection, iou in zip(detections, pairwise_iou(extent, boxes)[0]):
        detection["reference_box_iou"] = float(iou)
        if detection.get("polygons"):
            mask = np.zeros_like(expected)
            cv2.fillPoly(mask, contour_arrays(detection), 1)
            detection["reference_mask_iou"] = float((mask & expected).sum() / (mask | expected).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photo", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--boundary", type=Path)
    parser.add_argument("--boundary-classes", nargs="+", default=["Stain"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    image = cv2.imread(str(args.photo))
    if image is None:
        raise ValueError(f"Cannot read photo: {args.photo}")
    reference = json.loads(args.reference.read_text())
    if (image.shape[1], image.shape[0]) != tuple(reference["image_size"]) or sha256(args.photo) != reference["image_sha256"]:
        raise ValueError("Reference contour belongs to a different image.")
    target = np.asarray(reference["outline"], dtype=np.int32)
    args.output.mkdir(parents=True, exist_ok=True)

    baseline = from_run(args.baseline)
    start = perf_counter()
    before, _ = baseline._instances(image, baseline.confidence)
    latency = (perf_counter() - start) * 1000
    original = image.copy()
    for detection in before:
        x1, y1, x2, y2 = map(round, detection["box"])
        cv2.rectangle(original, (x1, y1), (x2, y2), (189, 111, 240), 2)
        cv2.putText(original, f"{detection['class_name']} {detection['confidence']:.1%}",
                    (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .45, (189, 111, 240), 1)
    del baseline

    boundary = None
    if args.boundary:
        lineage = json.loads((args.boundary / "lineage.json").read_text())
        boundary = Detector(model_path=args.boundary / lineage["checkpoint"], records=args.boundary)
    candidate = from_run(args.candidate, boundary=boundary, boundary_classes=args.boundary_classes)
    annotated, after, duration, _ = candidate.predict_photo(image, candidate.confidence)
    measure(image, before, target)
    measure(image, after, target)
    payload = {"photo": str(args.photo), "reference": reference, "before": before, "after": after,
               "before_ms": latency, "after_ms": duration, "after_model": candidate.model_info()}
    cv2.imwrite(str(args.output / "before.jpg"), original)
    cv2.imwrite(str(args.output / "after.jpg"), annotated)
    write_json(args.output / "reported-stain.json", payload)
    for key in ("before", "after"):
        print(key, [{k: v for k, v in row.items() if k != "polygons"} for row in payload[key]], flush=True)


if __name__ == "__main__":
    main()
