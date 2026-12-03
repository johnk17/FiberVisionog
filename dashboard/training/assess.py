"""Calibrate on validation and freeze settings before measuring the test split."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml

from .acquire import sha256
from .artifacts import write_json
from .verify_manifest import verify_manifest

METRIC_FLOOR = .001
MATCH_IOU = .5
THRESHOLDS = (.01, .025, .05, .075, .10, .15, .20, .25, .30, .40, .50, .60, .75)


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def draw_examples(output, items, threshold, names):
    """Show a held-out match and error for each class that has such a case."""
    from PIL import Image, ImageDraw, ImageOps

    examples = {}
    for item in items:
        selected = item["boxes"][:, 4] >= threshold
        boxes = item["boxes"][selected]
        for index, target in enumerate(item["truth"]):
            class_id = int(target[4])
            matched = bool(((boxes[:, 5] == class_id) & (item["ious"][index, selected] >= MATCH_IOU)).any())
            examples.setdefault((class_id, matched), (item, boxes))

    for (class_id, matched), (item, boxes) in examples.items():
        with Image.open(item["path"]) as original:
            photo = ImageOps.exif_transpose(original).convert("RGB")
        resized = ImageOps.contain(photo, (430, 430))
        x_scale, y_scale = resized.width / photo.width, resized.height / photo.height
        panel = Image.new("RGB", (resized.width * 2 + 12, resized.height + 32), "#222824")
        for column, (title, regions, color) in enumerate((
            ("Ground truth", item["truth"], "#bfe985"), ("Model predictions", boxes, "#ffb185")
        )):
            left = column * (resized.width + 12)
            panel.paste(resized, (left, 32))
            draw = ImageDraw.Draw(panel)
            draw.text((left + 6, 10), title, fill="white")
            for x1, y1, x2, y2, *values in regions.tolist():
                label = names[int(values[-1])]
                if len(values) == 2:
                    label += f" {values[0]:.1%}"
                box = [left + x1 * x_scale, 32 + y1 * y_scale, left + x2 * x_scale, 32 + y2 * y_scale]
                draw.rectangle(box, outline=color, width=2)
                draw.text((box[0], max(32, box[1] - 12)), label, fill="white", stroke_width=1, stroke_fill="black")
        directory = output / "examples"
        directory.mkdir(exist_ok=True)
        outcome = "matched" if matched else "missed"
        panel.save(directory / f"{names[class_id]}-{outcome}.jpg", quality=92)


def pairwise_iou(left, right):
    low = np.maximum(left[:, None, :2], right[None, :, :2])
    high = np.minimum(left[:, None, 2:], right[None, :, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=2)
    area_left = (left[:, 2:] - left[:, :2]).prod(axis=1)
    area_right = (right[:, 2:] - right[:, :2]).prod(axis=1)
    return intersection / np.maximum(area_left[:, None] + area_right[None, :] - intersection, 1e-9)


def small_low_contrast(image, targets, input_size):
    height, width = image.shape
    small, low = [], []
    scale = input_size / max(height, width)
    for x1, y1, x2, y2 in targets:
        small.append((x2-x1) * (y2-y1) * scale ** 2 < 32 ** 2)
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width, max(x1+1, int(np.ceil(x2)))), min(height, max(y1+1, int(np.ceil(y2))))
        horizontal, vertical = max(3, (x2-x1)//4), max(3, (y2-y1)//4)
        inner = image[y1:y2, x1:x2]
        outer = image[max(0, y1-vertical):y2+vertical, max(0, x1-horizontal):x2+horizontal]
        ring_size = outer.size - inner.size
        if not inner.size or ring_size <= 0:
            low.append(False)
            continue
        ring_mean = (outer.sum(dtype=np.float64) - inner.sum(dtype=np.float64)) / ring_size
        low.append(abs(inner.mean() - ring_mean) < 12.75)
    return np.asarray(small, dtype=bool), np.asarray(low, dtype=bool)


def predictions(model, images, settings, device):
    items = []
    for output in model.predict(
        source=str(images), stream=True, batch=1, imgsz=settings["imgsz"],
        conf=METRIC_FLOOR, iou=settings["nms_iou"], max_det=settings["max_det"],
        device=device, verbose=False,
    ):
        path = Path(output.path)
        boxes = output.boxes.data.cpu().numpy().copy()
        item = prediction_item(path, images, output.orig_img, boxes,
                               settings["imgsz"], sum(output.speed.values()))
        if model.task == "segment":
            item["mask_ious"] = predicted_mask_iou(images, path, output, item)
        items.append(item)
    return items


def predicted_mask_iou(images, path, output, item):
    result = np.zeros_like(item["ious"])
    if output.masks is None or not result.size:
        return result
    label = images.parent / "labels" / path.relative_to(images).with_suffix(".txt")
    contours = [np.asarray(line.split()[1:], dtype=float).reshape(-1, 2)
                for line in label.read_text().splitlines() if line.strip()]
    predictions = output.masks.data.cpu().numpy().astype(np.uint8)
    h, w = predictions.shape[-2:]
    src_h, src_w = output.orig_shape
    gain = min(h / src_h, w / src_w)
    span = np.asarray((src_w, src_h)) * gain
    offset = np.round((np.asarray((w, h)) - np.round(span)) / 2 - .1)
    areas = np.count_nonzero(predictions, axis=(1, 2))
    for index, contour in enumerate(contours):
        target = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(target, [np.round(contour * span + offset).astype(np.int32)], 1)
        area = cv2.countNonZero(target)
        for col in np.flatnonzero(item["ious"][index]):
            overlap = cv2.countNonZero(cv2.bitwise_and(target, predictions[col]))
            union = area + areas[col] - overlap
            result[index, col] = overlap / union if union else 0
    return result


def prediction_item(path, images, image, boxes, imgsz, latency):
    label = images.parent / "labels" / path.relative_to(images).with_suffix(".txt")
    height, width = image.shape[:2]
    labels = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
    targets = []
    for cls, *coords in labels:
        if len(coords) == 4:
            x, y, w, h = coords
            x1, y1, x2, y2 = x-w/2, y-h/2, x+w/2, y+h/2
        else:
            x1, x2 = min(coords[::2]), max(coords[::2])
            y1, y2 = min(coords[1::2]), max(coords[1::2])
        targets.append([x1*width, y1*height, x2*width, y2*height, cls])
    truth = np.asarray(targets, dtype=float).reshape(-1, 5)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small, low = small_low_contrast(gray, truth[:, :4], imgsz)
    thin = (truth[:, 2:4] - truth[:, :2]).min(axis=1) * (imgsz / max(height, width)) < 8
    return {"path": path, "truth": truth, "boxes": boxes, "small": small, "thin": thin, "low": low,
            "ious": pairwise_iou(truth[:, :4], boxes[:, :4]), "latency": latency}


def score(items, threshold, names, *, errors=None):
    """Match boxes one to one at IoU 0.50 and count errors by class and background."""
    background = len(names)
    confusion = np.zeros((background+1, background+1), dtype=int)
    matched_ious = defaultdict(list)
    image_counts = np.zeros((2, 2), dtype=int)
    cohorts = {key: [0, 0] for key in ("small", "thin", "low_contrast")}
    for item in items:
        truth, boxes = item["truth"], item["boxes"]
        selected = np.flatnonzero(boxes[:, 4] >= threshold)
        image_counts[int(bool(len(truth))), int(bool(len(selected)))] += 1
        ious = item["ious"][:, selected]
        rows, cols = np.where(ious >= MATCH_IOU)
        # Keep valid detections even if a wrong-class box overlaps more closely.
        matches = sorted(zip(rows, cols), key=lambda pair: (
            truth[pair[0], 4] != boxes[selected[pair[1]], 5], -ious[pair]))
        claimed_truth, claimed_boxes, correct_truth = set(), set(), set()
        wrong_class = set()
        for row, col in matches:
            if row in claimed_truth or col in claimed_boxes:
                continue
            actual, predicted = int(truth[row, 4]), int(boxes[selected[col], 5])
            confusion[actual, predicted] += 1
            if actual == predicted:
                matched_ious[actual].append(float(ious[row, col]))
                correct_truth.add(row)
            else:
                wrong_class.add(col)
            claimed_truth.add(row)
            claimed_boxes.add(col)
        for row in set(range(len(truth))) - claimed_truth:
            confusion[int(truth[row, 4]), background] += 1
        for col in set(range(len(selected))) - claimed_boxes:
            confusion[background, int(boxes[selected[col], 5])] += 1
        thin = item.get("thin", np.zeros(len(truth), dtype=bool))
        for key, indices in (("small", item["small"]), ("thin", thin), ("low_contrast", item["low"])):
            cohorts[key][0] += sum(bool(indices[row]) for row in correct_truth)
            cohorts[key][1] += int(indices.sum())
        if errors is not None:
            for row in sorted(set(range(len(truth))) - correct_truth):
                same = boxes[:, 5] == truth[row, 4]
                matches = item["ious"][row]
                if np.any((matches >= MATCH_IOU) & same & (boxes[:, 4] < threshold)):
                    clue = "same_class_candidate_below_confidence"
                elif np.any(matches[selected] >= MATCH_IOU):
                    clue = "overlaps_another_class_or_already_matched_detection"
                elif np.any(same):
                    clue = "no_same_class_candidate_at_matching_iou"
                else:
                    clue = "no_same_class_candidate_above_metric_floor"
                errors.append({
                    "kind": "false_negative", "file": item["path"].name,
                    "class": names[int(truth[row, 4])], "box": truth[row, :4].tolist(),
                    "small": bool(item["small"][row]), "thin": bool(thin[row]), "low_contrast": bool(item["low"][row]),
                    "diagnostic": clue,
                })
            for index in sorted((set(range(len(selected))) - claimed_boxes) | wrong_class):
                x1, y1, x2, y2, confidence, class_id = boxes[selected[index]].tolist()
                errors.append({"kind": "wrong_class_prediction" if index in wrong_class else "unmatched_prediction",
                               "file": item["path"].name,
                               "class": names[int(class_id)], "box": [x1, y1, x2, y2],
                               "confidence": confidence})

    def measured(tp, fp, fn, overlaps):
        return {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "precision": ratio(tp, tp+fp),
            "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn),
            "mean_matched_iou": float(np.mean(overlaps)) if overlaps else None,
            "false_negative_rate": ratio(fn, tp+fn),
        }

    per_class = []
    for index, name in enumerate(names):
        tp = confusion[index, index]
        fp = confusion[:, index].sum() - tp
        fn = confusion[index, :].sum() - tp
        per_class.append({"class_id": index, "class_name": name, **measured(tp, fp, fn, matched_ious[index])})
    tp, fp, fn = [sum(item[key] for item in per_class) for key in ("tp", "fp", "fn")]
    tn_image, fp_image, fn_image, tp_image = image_counts.ravel()
    latencies = [item["latency"] for item in items]
    return {
        "confidence": threshold, "matching_iou": MATCH_IOU,
        "overall": measured(tp, fp, fn, [iou for values in matched_ious.values() for iou in values]),
        "per_class": per_class,
        "confusion_labels": [*names, "Background"],
        "confusion_matrix": confusion.tolist(),
        "image_level": {
            "classes": ["Defect-free", "Defective"], "confusion_matrix": image_counts.tolist(),
            "false_positive_rate": ratio(fp_image, tn_image+fp_image),
            "false_negative_rate": ratio(fn_image, tp_image+fn_image),
            "defective_f1": ratio(2*tp_image, 2*tp_image+fp_image+fn_image),
        },
        "cohorts": {key: {"matched": matched, "instances": count, "recall": ratio(matched, count)}
                    for key, (matched, count) in cohorts.items()},
        "latency_ms": {"mean": float(np.mean(latencies)), "p95": float(np.quantile(latencies, .95)),
                       "scope": "Batch-one preprocessing, inference, and postprocessing"},
    }


def calibrate_clean(items, defect_threshold, max_false_clear, min_precision, min_cases):
    candidates = []
    positives = sum(bool(len(item["truth"])) for item in items)
    negatives = len(items) - positives
    for cutoff in sorted({METRIC_FLOOR, .005, .01, .025, .05, .075, .1, defect_threshold}):
        if cutoff > defect_threshold:
            continue
        evidence = clean_results(items, cutoff)
        if positives and negatives and evidence["correct"] >= min_cases:
            if evidence["false_clear_rate"] <= max_false_clear and evidence["precision"] >= min_precision:
                candidates.append((evidence["correct"], -evidence["incorrect"], cutoff, evidence))
    if candidates:
        _, _, threshold, evidence = max(candidates)
        return {"threshold": threshold, "validation": evidence}
    return {"threshold": None, "validation": {
        "clean_images": negatives, "defective_images": positives,
        "reason": "No threshold met the configured validation operating limits.",
    }}


def clean_results(items, cutoff):
    counts = [0, 0]
    positives = sum(bool(len(item["truth"])) for item in items)
    for item in items:
        if not len(item["boxes"]) or float(item["boxes"][:, 4].max()) < cutoff:
            counts[bool(len(item["truth"]))] += 1
    correct, incorrect = counts
    return {
        "correct": correct, "incorrect": incorrect, "precision": ratio(correct, correct+incorrect),
        "false_clear_rate": ratio(incorrect, positives), "clean_recall": ratio(correct, len(items)-positives),
        "clean_images": len(items)-positives, "defective_images": positives,
    }


def draw_report(output: Path, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    operating = result["operating_point"]
    names = [row["class_name"] for row in result["per_class"]]
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
    figure.suptitle("FabricVision held-out detection performance", fontsize=17)
    history = output / "results.csv"
    if history.is_file():
        with history.open(newline="") as stream:
            epochs = list(csv.DictReader(stream))
        for metric, label in (("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50–95")):
            axes[0, 0].plot([int(row["epoch"]) for row in epochs], [float(row[metric]) for row in epochs], label=label)
        axes[0, 0].set(title="Training validation history", xlabel="Epoch", ylabel="Average precision")
        axes[0, 0].legend()
    else:
        axes[0, 0].axis("off")
        axes[0, 0].text(.5, .5, "Archived training history unavailable", ha="center", va="center")
    axes[0, 1].bar(names, [row.get("mAP50", np.nan) for row in result["per_class"]], color="#2c776d")
    axes[0, 1].set(title="Held-out AP50 by defect", ylabel="AP50", ylim=(0, 1))
    axes[0, 1].tick_params(axis="x", labelrotation=55)
    matrix = np.asarray(operating["confusion_matrix"])
    labels = operating["confusion_labels"]
    axes[1, 0].imshow(matrix, cmap="Blues")
    axes[1, 0].set(title="Matched detection confusion", xlabel="Predicted", ylabel="Labeled",
                   xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels)
    axes[1, 0].tick_params(axis="x", labelrotation=30)
    for row, col in np.ndindex(matrix.shape):
        axes[1, 0].text(col, row, matrix[row, col], ha="center", va="center",
                        color="white" if matrix[row, col] > matrix.max() * .55 else "#1c2635")
    positions = np.arange(len(names))
    rows = operating["per_class"]
    axes[1, 1].bar(positions-.16, [row["precision"] or 0 for row in rows], width=.32, label="Precision")
    axes[1, 1].bar(positions+.16, [row["recall"] or 0 for row in rows], width=.32, label="Recall")
    axes[1, 1].set(title=f"Operating point at {operating['confidence']:.1%} confidence",
                   xticks=positions, xticklabels=names, ylim=(0, 1))
    axes[1, 1].tick_params(axis="x", labelrotation=55)
    axes[1, 1].legend()
    figure.savefig(output / "evaluation.png", dpi=150, facecolor="white")
    plt.close(figure)


def matches_training_data(data, audit, lineage):
    if sha256(audit) != lineage.get("audit_sha256"):
        return False
    digest = lineage.get("data_yaml_sha256")
    if sha256(data) == digest:
        return True
    if lineage.get("mode") != "full":
        return False
    # SageMaker records a Linux path in the otherwise unchanged dataset config.
    original = PurePosixPath(lineage["config"]["data"])
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    config["path"] = original.parent.as_posix()
    contents = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    return hashlib.sha256(contents).hexdigest() == digest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--metric-batch", type=int, default=8)
    parser.add_argument("--reference", action="store_true", help="Evaluate an archived checkpoint on a new audited split")
    parser.add_argument("--max-false-clear-rate", type=float, default=.02)
    parser.add_argument("--min-clean-precision", type=float, default=.90)
    parser.add_argument("--min-clean-cases", type=int, default=20)
    parser.add_argument("--validation-sizes", type=int, nargs="+",
                        help="Compare predeclared inference sizes on validation and freeze the best one.")
    parser.add_argument("--nms-ious", type=float, nargs="+",
                        help="Compare predeclared NMS IoUs on validation before freezing the operating point.")
    args = parser.parse_args(argv)
    if args.metric_batch < 1:
        parser.error("Metric batch must be positive.")
    if args.validation_sizes and (args.split != "validation" or any(size < 32 or size % 32 for size in args.validation_sizes)):
        parser.error("Validation sizes must be positive multiples of 32 and may be set during validation only.")
    if args.nms_ious and (args.split != "validation" or any(not 0 < iou < 1 for iou in args.nms_ious)):
        parser.error("NMS IoUs must be between zero and one and may be set during validation only.")

    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    SETTINGS.update({"sync": False})
    output = args.run.resolve()
    lineage = json.loads((output / "lineage.json").read_text())
    if lineage.get("purpose") in {"reviewed-debug-overfit", "infrastructure-smoke"} or lineage.get("mode") == "smoke":
        raise ValueError("Diagnostic checkpoints cannot be used for release evaluation.")
    audit = json.loads(args.audit.read_text())
    checkpoint = output / lineage["checkpoint"]
    digest = sha256(checkpoint)
    if lineage["status"] != "completed" or digest != lineage["checkpoint_sha256"]:
        raise ValueError("Evaluation requires a completed, verified run.")
    if not args.reference and not matches_training_data(args.data, args.audit, lineage):
        raise ValueError("Dataset configuration differs from training lineage.")
    if audit["class_names"] != lineage.get("class_names", audit["class_names"]):
        raise ValueError("Dataset and checkpoint class order differ.")
    if "manifest_sha256" in audit:
        verify_manifest(args.data.resolve(), audit)
    if (output / f"{args.split}.json").exists() or (output / "test.json").exists():
        raise ValueError("Evaluation already exists. Use a new run for an independent experiment.")
    frozen_path = output / "frozen-settings.json"
    settings = {
        "checkpoint_sha256": digest, "dataset_version": audit["dataset_version"],
        "imgsz": lineage["config"]["imgsz"], "nms_iou": .45, "max_det": lineage["config"].get("max_det", 100),
    }
    if args.split == "test":
        frozen = json.loads(frozen_path.read_text())
        if any(frozen[key] != value for key, value in settings.items() if key not in {"imgsz", "nms_iou"}):
            raise ValueError("Frozen settings differ from model or data.")
        settings = frozen
    else:
        if frozen_path.exists():
            raise ValueError("Validation settings are already frozen.")
        settings["photo_detail"] = False
        shutil.copyfile(args.audit, output / "audit.json")

    model = YOLO(str(checkpoint))
    names = list(model.names.values())
    if names != audit["class_names"]:
        raise ValueError("Checkpoint class names differ from the prepared dataset.")
    if model.task != lineage.get("task", "detect"):
        raise ValueError("Checkpoint task differs from training lineage.")
    split = "val" if args.split == "validation" else "test"
    dataset = yaml.safe_load(args.data.read_text())
    dataset_root = Path(dataset.get("path", args.data.parent))
    if not dataset_root.is_absolute():
        dataset_root = args.data.parent / dataset_root
    image_dir = (dataset_root / dataset[split]).resolve()
    trials = []
    standards = {}
    sizes = dict.fromkeys(args.validation_sizes or [settings["imgsz"]])
    ious = dict.fromkeys(args.nms_ious or [settings["nms_iou"]])
    for size in sizes:
        for iou in ious:
            measured = model.val(
                data=str(args.data.resolve()), split=split, imgsz=size, batch=args.metric_batch, device=args.device,
                conf=METRIC_FLOOR, iou=iou, max_det=settings["max_det"], plots=True,
                workers=0, project=str(output / "metrics"), name=f"{args.split}-{size}-iou{iou:g}", verbose=False,
            )
            geometry = measured.seg if model.task == "segment" else measured.box
            trials.append({"imgsz": size, "nms_iou": iou, "mAP50": float(geometry.map50),
                           "mAP50_95": float(geometry.map), "speed_ms_per_image": measured.speed})
            standards[size, iou] = measured
    chosen = max(trials, key=lambda row: (row["mAP50_95"], row["mAP50"], -row["imgsz"], -row["nms_iou"]))
    settings["imgsz"] = chosen["imgsz"]
    settings["nms_iou"] = chosen["nms_iou"]
    standard = standards[settings["imgsz"], settings["nms_iou"]]
    items = predictions(model, image_dir, settings, args.device)
    audit_split = "valid" if split == "val" else split
    expected = audit["counts"][audit_split]
    expected_clean = expected.get("clean", expected.get("verified_empty_labels", 0))
    if len(items) != expected["accepted"] or sum(not len(item["truth"]) for item in items) != expected_clean:
        raise ValueError("Evaluated image and verified clean counts must match the dataset audit.")
    mask_items = [{**item, "ious": item["mask_ious"]} for item in items] if model.task == "segment" else None

    if args.split == "validation":
        scored = [score(mask_items or items, threshold, names) for threshold in THRESHOLDS]
        best = max(scored, key=lambda result: (result["overall"]["f1"] or 0, result["confidence"]))
        settings["confidence"] = best["confidence"]
        geometry = "mask" if mask_items is not None else "box"
        settings["selection"] = f"Maximum localization micro F1 on validation at {geometry} IoU 0.50."
        settings["frozen_at_utc"] = datetime.now(timezone.utc).isoformat()
        settings["clean_decision"] = calibrate_clean(
            items, settings["confidence"], args.max_false_clear_rate,
            args.min_clean_precision, args.min_clean_cases,
        )
        settings["clean_acceptance"] = {
            "max_false_clear_rate": args.max_false_clear_rate, "min_precision": args.min_clean_precision,
            "min_correct_clean": args.min_clean_cases,
        }
        write_json(frozen_path, settings)
    errors = [] if args.split == "test" else None
    operating = score(items, settings["confidence"], names, errors=errors)

    keys = ("precision", "recall", "mAP50", "mAP50_95")
    ap = {}
    for index, class_id in enumerate(standard.box.ap_class_index):
        ap[int(class_id)] = {
            **dict(zip(keys, map(float, standard.box.class_result(index)))),
            "mAP75": float(standard.box.all_ap[index, 5]),
        }
    result = {
        "split": args.split, "checkpoint_sha256": digest, "dataset_version": settings["dataset_version"],
        "images": len(items), "metrics": {**dict(zip(keys, map(float, standard.box.mean_results()))),
                                          "mAP75": float(standard.box.map75)},
        "training_dataset_version": lineage["dataset_version"],
        "per_class": [{"class_id": index, "class_name": name, **ap.get(index, {})} for index, name in enumerate(names)],
        "operating_point": operating, "settings": settings, "speed_ms_per_image": standard.speed,
        "normal_false_alarm_rate": operating["image_level"]["false_positive_rate"],
        "factory_performance": "Not evaluated",
        "cohort_definition": "Small means area under 32² pixels. Thin means short side under 8 pixels. Both use the configured inference scale. Low contrast means mean grayscale difference from the surrounding ring below 5% of 255.",
        "frozen_settings_sha256": sha256(frozen_path),
    }
    if model.task == "segment":
        mask_ap = {int(class_id): dict(zip(keys, map(float, standard.seg.class_result(index))))
                   for index, class_id in enumerate(standard.seg.ap_class_index)}
        result["mask_metrics"] = dict(zip(keys, map(float, standard.seg.mean_results())))
        result["mask_per_class"] = [
            {"class_id": index, "class_name": name, **mask_ap.get(index, {})}
            for index, name in enumerate(names)
        ]
        for row in [result["mask_metrics"], *result["mask_per_class"]]:
            if "precision" in row:
                precision, recall = row["precision"], row["recall"]
                row["f1"] = ratio(2 * precision * recall, precision + recall)
        result["mask_operating_point"] = score(mask_items, settings["confidence"], names)
    cutoff = settings["clean_decision"]["threshold"]
    if cutoff is not None:
        result["clean_decision"] = clean_results(items, cutoff)
    if args.split == "validation":
        result["threshold_selection"] = {str(row["confidence"]): row["overall"] for row in scored}
        result["input_size_selection"] = trials
    else:
        draw_report(output, result)
        draw_examples(output, items, settings["confidence"], names)
        write_json(output / "test-errors.json", {"matching_iou": MATCH_IOU, "confidence": settings["confidence"],
                                                 "records": errors})
    write_json(output / f"{args.split}.json", result)
    print(json.dumps({"split": args.split, "mAP": result["metrics"], "mask_metrics": result.get("mask_metrics"), "operating": operating["overall"],
                      "image_level": operating["image_level"], "clean_decision": settings["clean_decision"]}, indent=2))


if __name__ == "__main__":
    main()
