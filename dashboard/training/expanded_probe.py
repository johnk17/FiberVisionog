"""Measure clean alarms and loose-tail localization on reserved expanded cohorts."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .assess import pairwise_iou, ratio
from .fit import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO
    from .acquire import sha256

    torch.set_num_threads(2)
    lineage = json.loads((args.run / "lineage.json").read_text())
    settings = json.loads((args.run / "frozen-settings.json").read_text())
    checkpoint = args.run / lineage["checkpoint"]
    if sha256(checkpoint) != lineage["checkpoint_sha256"] or settings["checkpoint_sha256"] != lineage["checkpoint_sha256"]:
        raise ValueError("Expected an evaluated, hash-verified checkpoint.")
    model = YOLO(str(checkpoint.resolve()))
    options = {"device": args.device, "imgsz": settings["imgsz"], "conf": settings["confidence"],
               "iou": settings["nms_iou"], "max_det": settings.get("max_det", 100), "verbose": False}
    combined = args.root / "combined-yolo"
    audits = [json.loads(line) for line in (combined / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    clean = [row for row in audits if not row["exclusion"] and row["split"] == "test" and row["clean"]]
    if not clean:
        raise ValueError("No verified clean independent images are available.")
    started = perf_counter()
    alarms = {}
    for start in range(0, len(clean), 4):
        group = clean[start:start + 4]
        paths = [str(combined / row["output"]) for row in group]
        for prediction, row in zip(model.predict(paths, stream=True, **options), group, strict=True):
            item = alarms.setdefault(row["source"], {"images": 0, "false_alarms": 0})
            item["images"] += 1
            item["false_alarms"] += bool(len(prediction.boxes))
    latency = (perf_counter() - started) * 1000 / len(clean)
    for item in alarms.values():
        item["false_alarm_rate"] = ratio(item["false_alarms"], item["images"])

    benchmark = args.root / "loose-thread-benchmark"
    args.output.mkdir(parents=True, exist_ok=True)
    cases = []
    native_loose_thread = "LooseThread" in model.names.values()
    target = "LooseThread" if native_loose_thread else "ThreadError"
    with (benchmark / "groups.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            path = benchmark / "test/images" / row["image"]
            prediction = model.predict(str(path), **options)[0]
            height, width = prediction.orig_shape
            lines = (benchmark / "test/labels" / f"{path.stem}.txt").read_text().splitlines()
            boxes = []
            for line in lines:
                _, x, y, w, h = map(float, line.split())
                boxes.append([(x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height])
            targets = np.asarray(boxes).reshape(-1, 4)
            detections = prediction.boxes.data.cpu().numpy()
            candidates = [item[:4] for item in detections if model.names[int(item[5])] == target]
            overlaps = pairwise_iou(targets, np.asarray(candidates).reshape(-1, 4))
            matches, used = set(), set()
            for gt, pred in sorted(zip(*np.where(overlaps >= .5)), key=lambda pair: -overlaps[pair]):
                if gt not in matches and pred not in used:
                    matches.add(gt)
                    used.add(pred)
            result_image = args.output / (path.stem + "-prediction.jpg")
            prediction.save(filename=str(result_image))
            cases.append({"image": row["image"], "asset": result_image.name, "targets": len(targets),
                          "candidates": len(candidates), "matched": len(matches),
                          "all_prediction_classes": [model.names[int(item[5])] for item in detections]})

    matched = sum(row["matched"] for row in cases)
    write_json(args.output / "expanded-probe.json", {
        "checkpoint_sha256": lineage["checkpoint_sha256"], "deployment_settings": options,
        "clean_test": alarms, "clean_batch_mean_ms_per_image": latency,
        "clean_false_alarm_rate": ratio(sum(item["false_alarms"] for item in alarms.values()), len(clean)),
        "loose_tail": {
            "cases": cases, "one_capture_session": True, "class_used": target,
            "precision": ratio(matched, sum(row["candidates"] for row in cases)),
            "recall": ratio(matched, sum(row["targets"] for row in cases)),
            "interpretation": "LooseThread class" if native_loose_thread else "ThreadError localization proxy only",
        },
    })


if __name__ == "__main__":
    main()
