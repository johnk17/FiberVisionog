"""Compare full-frame and overlapping-tile inference on reviewed loose-thread images."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from .acquire import sha256
from .assess import pairwise_iou
from .fit import write_json


def infer(model, frame, options, tiled=False):
    """Map tile coordinates back to the source image and merge duplicate boxes."""
    import torch
    from torchvision.ops import batched_nms

    whole = model.predict(frame, **options)[0].boxes.data
    if not tiled:
        return whole
    height, width = frame.shape[:2]
    crop_w, crop_h = (width + 64) // 2, (height + 64) // 2
    crop_w, crop_h = min(crop_w, width), min(crop_h, height)
    boxes = [whole]
    for y in sorted({0, height - crop_h}):
        for x in sorted({0, width - crop_w}):
            local = frame[y:y + crop_h, x:x + crop_w]
            result = model.predict(local, **options)[0].boxes.data.clone()
            # Interior tile borders truncate objects. The full-frame pass can
            # still detect these boxes, and a second crop may contain them.
            keep = torch.ones(len(result), dtype=torch.bool, device=result.device)
            if x:
                keep &= result[:, 0] > 4
            if y:
                keep &= result[:, 1] > 4
            if x + crop_w < width:
                keep &= result[:, 2] < crop_w - 4
            if y + crop_h < height:
                keep &= result[:, 3] < crop_h - 4
            result = result[keep]
            result[:, :4] += result.new_tensor([x, y, x, y])
            boxes.append(result)
    joined = torch.cat(boxes)
    return joined[batched_nms(joined[:, :4], joined[:, 4], joined[:, 5], options["iou"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--external", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    lineage = json.loads((args.run / "lineage.json").read_text())
    frozen = json.loads((args.run / "frozen-settings.json").read_text())
    path = args.run / lineage["checkpoint"]
    if sha256(path) != lineage["checkpoint_sha256"] or lineage["checkpoint_sha256"] != frozen["checkpoint_sha256"]:
        raise ValueError("Weights and validation settings do not match.")
    model = YOLO(str(path.resolve()))
    destination = next((index for index, name in model.names.items() if name == "LooseThread"), None)
    native = destination is not None
    if destination is None:
        destination = next(index for index, name in model.names.items() if name == "ThreadError")
    classes = yaml.safe_load((args.dataset / "data.yaml").read_text())["names"]
    thread = next(index for index, name in classes.items() if name == "LooseThread")
    options = {"device": args.device, "conf": frozen["confidence"], "iou": frozen["nms_iou"], "verbose": False}
    cases = []
    for root, split, label_id, cohort in (
        (args.dataset, "valid", thread, "validation"),
        (args.dataset, "test", thread, "combined_test"),
        (args.external, "test", 0, "outside_test"),
    ):
        for label in sorted((root / split / "labels").glob("*.txt")):
            coords = []
            for line in label.read_text().splitlines():
                index, x, y, w, h = map(float, line.split())
                if index == label_id:
                    coords.append([x-w/2, y-h/2, x+w/2, y+h/2])
            if coords:
                cases.append((root / split / "images" / f"{label.stem}.jpg", np.array(coords), cohort))
    args.output.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, size, tiles in (("full_frozen", frozen["imgsz"], False), ("full_640", 640, False),
                               ("full_plus_tiles", frozen["imgsz"], True)):
        cohorts = {}
        for path, boxes, cohort in cases:
            frame = cv2.imread(str(path))
            height, width = frame.shape[:2]
            truth = boxes * [width, height, width, height]
            started = perf_counter()
            prediction = infer(model, frame, {**options, "imgsz": size}, tiles).detach().cpu().numpy()
            latency = (perf_counter() - started) * 1000
            matching_class = prediction[prediction[:, 5] == destination]
            overlaps = pairwise_iou(truth, matching_class[:, :4])
            seen_boxes, seen_gt = set(), set()
            for i, j in sorted(zip(*np.where(overlaps >= .5)), key=lambda pair: -overlaps[pair]):
                if i not in seen_gt and j not in seen_boxes:
                    seen_gt.add(i)
                    seen_boxes.add(j)
            stats = cohorts.setdefault(cohort, {"images": 0, "targets": 0, "matched": 0, "candidates": 0,
                                                "elapsed_ms": 0})
            stats["images"] += 1
            stats["targets"] += len(truth)
            stats["matched"] += len(seen_gt)
            stats["candidates"] += len(matching_class)
            stats["elapsed_ms"] += latency
            if cohort != "validation":
                for box in matching_class:
                    x1, y1, x2, y2 = map(int, box[:4])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 210, 40), 2)
                cv2.imwrite(str(args.output / f"{name}-{path.name}"), frame)
        for values in cohorts.values():
            values["mean_ms"] = values["elapsed_ms"] / values["images"]
        records[name] = cohorts
    write_json(args.output / "tile-comparison.json", {
        "checkpoint_sha256": lineage["checkpoint_sha256"], "threshold": frozen["confidence"],
        "class": model.names[destination], "native_loose_thread": native, "results": records,
        "scope": "Positive-only small cohort at box IoU 0.50. Candidate counts do not establish clean-fabric false alarms.",
    })


if __name__ == "__main__":
    main()
