"""Build a reproducible CPU-only presentation evaluation from existing weights."""

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class

from backend.geometry import suppress_duplicates
from training.acquire import sha256
from training.assess import THRESHOLDS, draw_report, prediction_item, score
from training.fit import write_json
from training.tile_probe import infer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data/expanded/fabric-v4-refresh/combined-yolo"
COLAB = ROOT.parent / "kaggle-checkpoints"
LEGACY = ROOT / "runtime/full-supplied-20261125"
OLD = LEGACY / "experiment/frozen-backbone"
OUT = ROOT.parent / "FiberVision-Presentation"
EXPECTED = "65b1ec1a845ecceaf8ff55798b30063cc2081c687344949c84d756c8c98468e9"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def manifest(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sample(rows, split, names):
    """Select by label and stable hash before viewing any model predictions."""
    pool = sorted((r for r in rows if r["split"] == split),
                  key=lambda r: hashlib.sha256(("presentation-v1:" + r["digest"]).encode()).digest())
    picked = {}
    clean = [r for r in pool if r["clean"]][:14]
    for name in names:
        matches = [r for r in pool if any(b[0] == name for b in r["boxes"])]
        limit = len(matches) if name == "LooseThread" else (7 if name in names[:4] else 4)
        for row in matches[:limit]:
            picked[row["output"]] = row
    picked.update((r["output"], r) for r in clean)
    return list(picked.values())


def scan(model, cases, size, tiled=False):
    """Apply the same duplicate suppression used by the running dashboard."""
    options = dict(device="cpu", imgsz=size, conf=.001, iou=.45, max_det=100, verbose=False)
    items = []
    for row in cases:
        path = DATA / row["output"]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Unreadable audited image: {path}")
        start = perf_counter()
        boxes = infer(model, image, options, tiled).cpu().numpy()
        detections = [{"class_id": int(b[5]), "confidence": float(b[4]), "box": b[:4]} for b in boxes]
        kept = suppress_duplicates(detections)
        boxes = np.array([[*r["box"], r["confidence"], r["class_id"]] for r in kept]).reshape(-1, 6)
        items.append(prediction_item(path, path.parent, image, boxes, size, (perf_counter() - start) * 1000))
    return items


def shared(items, names, classes):
    """Compare on the same four labels, leaving true clean images in the cohort."""
    lookup = {names.index(name): i for i, name in enumerate(classes)}
    subset = []
    for item in items:
        truth, boxes = item["truth"], item["boxes"]
        gt = np.isin(truth[:, 4], list(lookup))
        if len(truth) and not gt.any():
            continue
        pred = np.isin(boxes[:, 5], list(lookup))
        truth, boxes = truth[gt].copy(), boxes[pred].copy()
        truth[:, 4] = [lookup[int(i)] for i in truth[:, 4]]
        boxes[:, 5] = [lookup[int(i)] for i in boxes[:, 5]]
        subset.append({**item, "truth": truth, "boxes": boxes, "small": item["small"][gt],
                       "low": item["low"][gt], "ious": item["ious"][np.ix_(gt, pred)]})
    return subset


def calibrate(items, names):
    trials = [score(items, confidence, names) for confidence in THRESHOLDS]
    return max(trials, key=lambda row: (row["overall"]["f1"] or 0, row["confidence"]))


def average_precision(items, names):
    """Measure confidence-ranked detection AP at ten overlap thresholds."""
    hits, conf, pred_classes, targets = [], [], [], []
    for item in items:
        truth, boxes = item["truth"], item["boxes"]
        targets.extend(truth[:, 4])
        ious = item["ious"] * (truth[:, 4, None] == boxes[None, :, 5])
        match = np.zeros((len(boxes), 10), dtype=bool)
        for col, value in enumerate(np.linspace(.5, .95, 10)):
            pairs = np.argwhere(ious >= value)
            used = set()
            for gt, pred in sorted(pairs.tolist(), key=lambda pair: -ious[tuple(pair)]):
                if gt not in used and not match[pred, col]:
                    match[pred, col] = True
                    used.add(gt)
        hits.extend(match)
        conf.extend(boxes[:, 4])
        pred_classes.extend(boxes[:, 5])
    _, _, p, r, _, ap, labels, *_ = ap_per_class(
        np.asarray(hits).reshape(-1, 10), np.asarray(conf), np.asarray(pred_classes), np.asarray(targets))
    values = {int(i): {"mAP50": float(a[0]), "mAP50_95": float(a.mean()),
                      "precision": float(precision), "recall": float(recall)}
              for i, a, precision, recall in zip(labels, ap, p, r)}
    metrics = dict(mAP50=float(ap[:, 0].mean()), mAP50_95=float(ap.mean()),
                   precision=float(p.mean()), recall=float(r.mean()))
    return metrics, [{"class_id": i, "class_name": name, **values.get(i, {})} for i, name in enumerate(names)]


def map_results(items, names, settings, version, settings_hash=None):
    metrics, per_class = average_precision(items, names)
    return {**settings, "training_dataset_version": version, "images": len(items), "metrics": metrics,
            "per_class": per_class, "operating_point": score(items, settings["confidence"], names),
            "scope": "Preselected stratified presentation subset of the audited split.",
            "clean_images": sum(not len(item["truth"]) for item in items),
            "frozen_settings_sha256": settings_hash}


def examples(items, names, confidence, folder):
    """Save source photos and visual comparisons with annotation-verified matches."""
    cases, seen = [], Counter()
    for item in items:
        outcome = score([item], confidence, names)["overall"]
        if not len(item["truth"]):
            category = "clean-false-alarm" if outcome["fp"] else "clean-no-detection"
        elif outcome["tp"]:
            category = "correct-detection"
        else:
            category = "miss-or-misclassification"
        defects = sorted({names[int(box[4])] for box in item["truth"]})
        key = category, tuple(defects)
        if seen[key] >= 2 or sum(row["category"] == category for row in cases) >= 8:
            continue
        seen[key] += 1
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{len(cases)+1:02d}-{category}-{'-'.join(defects) or 'clean'}"
        source = folder / (stem + "-upload.jpg")
        shutil.copyfile(item["path"], source)
        image = cv2.imread(str(source))
        left, right = image.copy(), image.copy()
        for box in item["truth"]:
            draw_box(left, box, names[int(box[4])], (76, 202, 96))
        for box in item["boxes"]:
            if box[4] >= confidence:
                draw_box(right, box, f"{names[int(box[5])]} {box[4]:.1%}", (76, 177, 255))
        width = left.shape[1]
        board = cv2.copyMakeBorder(np.hstack((left, right)), 34, 0, 0, 0, cv2.BORDER_CONSTANT)
        for caption, x in (("AUDITED LABELS", 8), ("MODEL PREDICTIONS", width + 8)):
            cv2.putText(board, caption, (x, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(folder / (stem + "-annotated.jpg")), board)
        cases.append({"image": source.name, "annotation": stem + "-annotated.jpg", "source": item["path"].name,
                      "category": category, "labels": defects, "tp": outcome["tp"], "fp": outcome["fp"], "fn": outcome["fn"]})
    write_json(folder / "examples.json", cases)


def draw_box(image, box, title, color):
    x1, y1, x2, y2 = map(int, box[:4])
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    x = max(0, min(x1, image.shape[1] - 135))
    y = max(14, y1 - 3)
    cv2.putText(image, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, title, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    audit = read(DATA / "audit.json")
    if audit["dataset_version"] != EXPECTED:
        raise ValueError("Wrong dataset release.")
    all_rows = manifest(DATA / "manifest.jsonl")
    canonical = json.dumps(all_rows, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != EXPECTED:
        raise ValueError("Dataset manifest fingerprint mismatch.")
    names = audit["class_names"]
    old_lineage = read(OLD / "lineage.json")
    old_settings = read(OLD / "frozen-settings.json")
    old_names = old_lineage["class_names"]
    paths = {"YOLOv8m": COLAB / "best.pt", "YOLO11n": OLD / old_lineage["checkpoint"]}
    hashes = {name: sha256(path) for name, path in paths.items()}
    if hashes != {"YOLOv8m": "78e0a7f91f0f635ccf681720b6bc572cba7d8235550bb21e8b380c66328a3eeb",
                  "YOLO11n": old_lineage["checkpoint_sha256"]}:
        raise ValueError("Checkpoint provenance mismatch.")
    models = {name: YOLO(str(path)) for name, path in paths.items()}
    if list(models["YOLOv8m"].names.values()) != names or list(models["YOLO11n"].names.values()) != old_names:
        raise ValueError("Checkpoint class order differs from its source.")
    # Exclude captures and exact pixels seen during the incumbent's fitting or validation.
    old_seen = [r for r in manifest(LEGACY / "dataset/manifest.jsonl") if r["split"] in ("train", "valid") and r["output"]]
    blocked_pixels = {r["pixel_hash"] for r in old_seen}
    blocked_captures = {(r["source"], r["capture"]) for r in old_seen}
    cases = [r for r in all_rows if r["output"] and not r["exclusion"]
             and r["pixel_hash"] not in blocked_pixels and (r["source"], r["capture"]) not in blocked_captures]
    splits = {split: sample(cases, split, names) for split in ("valid", "test")}
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "cohorts.json", {key: [r["output"] for r in rows] for key, rows in splits.items()})

    variants = {"YOLOv8m full": ("YOLOv8m", 640, False), "YOLOv8m tiled": ("YOLOv8m", 640, True),
                "YOLO11n full": ("YOLO11n", old_settings["imgsz"], False)}
    results, thresholds = {}, {}
    for split, rows in splits.items():
        for mode, (name, size, tiled) in variants.items():
            print(f"{split}: {mode} on {len(rows)} images", flush=True)
            # The incumbent uses its native four-class IDs, so first parse labels
            # with the v4 order and then remap the first four classes for scoring.
            items = scan(models[name], rows, size, tiled)
            results[split, mode] = items
            active = names if name == "YOLOv8m" else old_names
            native = items if name == "YOLOv8m" else shared(items, names, old_names)
            common = shared(items, names, old_names)
            if split == "valid":
                thresholds[mode] = (calibrate(native, active), calibrate(common, old_names))
        if split == "valid":
            # Choose a real-time full-frame model before scoring the held-out images.
            selected = max(("YOLOv8m full", "YOLO11n full"),
                           key=lambda mode: (thresholds[mode][1]["overall"]["f1"] or 0))
    comparison = {}
    for mode, (name, size, _) in variants.items():
        validation, common_validation = thresholds[mode]
        test = results["test", mode]
        common = shared(test, names, old_names)
        active = names if name == "YOLOv8m" else old_names
        native = test if name == "YOLOv8m" else common
        comparison[mode] = {
            "input_size": size, "common_images": len(common),
            "validation_shared": common_validation["overall"],
            "test_shared": score(common, common_validation["confidence"], old_names),
            "test_shared_ap": average_precision(common, old_names)[0],
            "validation_native": validation["overall"],
            "test_native": score(native, validation["confidence"], active),
        }
    write_json(OUT / "comparison.json", {"selected": selected, "selection": "Highest shared-class validation F1 among full-frame models.",
                                       "shared_classes": old_names, "variants": comparison,
                                       "validation_images": len(splits["valid"]), "test_images": len(splits["test"])})
    print(f"Selected {selected} on shared validation F1.", flush=True)

    for mode in ("YOLOv8m full", "YOLO11n full"):
        name, size, _ = variants[mode]
        lineage = dict(old_lineage)
        if name == "YOLOv8m":
            config = dict(torch.load(paths[name], map_location="cpu", weights_only=False)["train_args"])
            lineage = dict(schema_version=2, status="interrupted", architecture="YOLOv8m", task="detect",
                           initialization="COCO transfer learning with 10 frozen backbone layers",
                           initial_checkpoint_source="Official Ultralytics YOLOv8m COCO",
                           initial_checkpoint_sha256="5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
                           class_names=names, dataset_version=EXPECTED, config=config,
                           evaluation_snapshot=True, completed_epochs=16, selected_epoch=14)
        active = names if name == "YOLOv8m" else old_names
        output = OUT / ("records-v8m" if name == "YOLOv8m" else "records-11n")
        output.mkdir(exist_ok=True)
        settings = {"checkpoint_sha256": hashes[name], "dataset_version": EXPECTED, "imgsz": size,
                    "nms_iou": .45, "max_det": 100, "photo_detail": False, "confidence": thresholds[mode][0]["confidence"],
                    "clean_decision": {"threshold": None}}
        lineage["checkpoint_sha256"] = hashes[name]
        write_json(output / "lineage.json", lineage)
        write_json(output / "frozen-settings.json", settings)
        write_json(output / "comparison.json", read(OUT / "comparison.json"))
        validation = results["valid", mode]
        test = results["test", mode]
        if name == "YOLO11n":
            validation, test = shared(validation, names, active), shared(test, names, active)
        subset = dict(audit)
        subset["full_dataset_counts"] = audit["counts"]
        subset["counts"] = dict(audit["counts"])
        for key, items in (("valid", validation), ("test", test)):
            subset["counts"][key] = {"accepted": len(items), "clean": sum(not len(i["truth"]) for i in items),
                "instances": dict(Counter(active[int(box[4])] for item in items for box in item["truth"]))}
        write_json(output / "audit.json", subset)
        write_json(output / "validation.json", map_results(validation, active, settings, lineage["dataset_version"]))
        tested = map_results(test, active, settings, lineage["dataset_version"], sha256(output / "frozen-settings.json"))
        write_json(output / "test.json", tested)
        shutil.copyfile((COLAB if name == "YOLOv8m" else OLD) / "results.csv", output / "results.csv")
        draw_report(output, tested)
        examples(test, active, settings["confidence"], OUT / f"{name}-examples")
    OUT.joinpath("active-model.txt").write_text(selected.split()[0], encoding="utf-8")


if __name__ == "__main__":
    main()
