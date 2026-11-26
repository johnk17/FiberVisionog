"""Calibrate full-frame versus tiled inference for the finished-garment thread detector."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .acquire import sha256
from .assess import METRIC_FLOOR, THRESHOLDS, prediction_item, score
from .fit import write_json


def tile_origins(length, side):
    count = math.ceil((length-side)/(side*.75)) + 1
    return np.linspace(0, length-side, count).round().astype(int)


def scan(model, image, imgsz, confidence, mode):
    import torch
    from torchvision.ops import nms

    height, width = image.shape[:2]
    scale = min(1.0, 1200/max(width, height))
    if mode == "tiled" and scale < 1:
        reduced = cv2.resize(image, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
    else:
        reduced = image
    work_height, work_width = reduced.shape[:2]
    windows = [(0, 0, work_width, work_height)]
    side = min(min(work_height, work_width), max(256, min(416, round(.60*min(work_height, work_width)))))
    if mode == "tiled" and (work_width > side or work_height > side):
        windows.extend((x, y, x+side, y+side) for y in tile_origins(work_height, side)
                       for x in tile_origins(work_width, side))
    inputs = [reduced[top:bottom, left:right] for left, top, right, bottom in windows]
    results = model.predict(inputs, imgsz=imgsz, conf=confidence, iou=.45, max_det=40, batch=8, device="cpu", verbose=False)
    predictions = []
    for (left, top, right, bottom), result in zip(windows, results):
        boxes = result.boxes.data.cpu().clone()
        if left > 0:
            boxes = boxes[boxes[:, 0] > 3]
        if top > 0:
            boxes = boxes[boxes[:, 1] > 3]
        if right < work_width:
            boxes = boxes[boxes[:, 2] < right-left-3]
        if bottom < work_height:
            boxes = boxes[boxes[:, 3] < bottom-top-3]
        boxes[:, :4] += boxes.new_tensor([left, top, left, top])
        predictions.append(boxes)

    boxes = torch.cat(predictions)
    boxes[:, :4] *= boxes.new_tensor([width/work_width, height/work_height, width/work_width, height/work_height])
    return boxes[nms(boxes[:, :4], boxes[:, 4], .45)[:100]].numpy()


def metrics(items, threshold):
    return {"all": score(items, threshold, ["ThreadError"]),
            "garments": score([item for item in items if item["path"].name.startswith("garments-")], threshold, ["ThreadError"]),
            "stitchingnet": score([item for item in items if item["path"].name.startswith("stitchingnet-")], threshold, ["ThreadError"])}


def selected_rank(row):
    return ((row["garments"]["overall"]["f1"] or 0) + (row["stitchingnet"]["overall"]["f1"] or 0)) / 2, row["all"]["confidence"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--photo", metavar=("NAME", "PATH"), nargs=2, action="append", default=[])
    args = parser.parse_args()

    import torch
    from time import perf_counter
    from ultralytics import YOLO

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    lineage = json.loads((args.run / "lineage.json").read_text(encoding="utf-8"))
    checkpoint = args.run / lineage["checkpoint"]
    digest = sha256(checkpoint)
    if lineage["status"] != "completed" or digest != lineage["checkpoint_sha256"] or lineage["class_names"] != ["ThreadError"]:
        raise ValueError("Expected a completed, verified, thread-only detector.")
    if sha256(args.dataset / "audit.json") != lineage["audit_sha256"] or sha256(args.dataset / "data.yaml") != lineage["data_yaml_sha256"]:
        raise ValueError("Benchmark dataset differs from the trained detector lineage.")
    if args.output.exists():
        raise ValueError("Choose a new report path.")

    raw_digests = {json.loads(row)["digest"] for row in (args.dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()}
    for name, path in args.photo:
        if sha256(Path(path)) in raw_digests:
            raise ValueError(f"External photo is present in the dataset: {name}")

    model = YOLO(str(checkpoint))
    imgsz = lineage["config"]["imgsz"]
    report = {"checkpoint_sha256": digest, "imgsz": imgsz, "validation": {}, "test": {}, "photos": {}}
    for split, key in (("valid", "validation"), ("test", "test")):
        images = args.dataset / split / "images"
        for mode in ("full", "tiled"):
            items = []
            for path in sorted(images.glob("*.jpg")):
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
                started = perf_counter()
                boxes = scan(model, image, imgsz, METRIC_FLOOR, mode)
                items.append(prediction_item(path, images, image, boxes, imgsz, (perf_counter()-started)*1000))
            if split == "valid":
                report[key][mode] = max((metrics(items, value) for value in THRESHOLDS), key=selected_rank)
            else:
                report[key][mode] = metrics(items, report["validation"][mode]["all"]["confidence"])
            summary = report[key][mode]
            print(json.dumps({"split": key, "mode": mode, "confidence": summary["all"]["confidence"],
                              **{name: value["overall"] for name, value in summary.items()}}), flush=True)
        if split == "valid":
            report["selected_mode"] = max(report["validation"], key=lambda mode: selected_rank(report["validation"][mode]))

    mode = report["selected_mode"]
    threshold = report["validation"][mode]["all"]["confidence"]
    for name, source in args.photo:
        image = cv2.imdecode(np.fromfile(Path(source), dtype=np.uint8), cv2.IMREAD_COLOR)
        boxes = scan(model, image, imgsz, threshold, mode)
        report["photos"][name] = [{"box": row[:4], "confidence": row[4]} for row in boxes.tolist()]
        print(json.dumps({"photo": name, "mode": mode, "detections": report["photos"][name]}), flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
