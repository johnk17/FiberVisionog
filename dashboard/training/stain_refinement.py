"""Fit a stain contour model from human masks and score it on detector proposals."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from backend.geometry import contour_arrays, suppress_duplicates
from .acquire import sha256
from .assess import pairwise_iou, ratio
from .fit import write_json
from .inspect_probe import from_run

SIDE = 144


def crop_region(image, box):
    x1, y1, x2, y2 = box
    cx, cy = (x1+x2)/2, (y1+y2)/2
    radius = max(14, 1.8 * max(x2-x1, y2-y1))
    h, w = image.shape[:2]
    return (max(0, round(cx-radius)), max(0, round(cy-radius)),
            min(w, round(cx+radius)), min(h, round(cy+radius)))


def features(image, region):
    x1, y1, x2, y2 = region
    scaled = cv2.resize(image[y1:y2, x1:x2], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    colors = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB).astype(np.float32)
    global_center = np.median(colors.reshape(-1, 3), axis=0)
    large = cv2.GaussianBlur(colors, (0, 0), 14)
    small = cv2.GaussianBlur(colors, (0, 0), 2.2)
    luma = colors[:, :, 0]
    spread = np.maximum(cv2.GaussianBlur(luma*luma, (0, 0), 2.2) - small[:, :, 0]**2, 0)
    return np.concatenate((colors, small-global_center, small-large, colors-small,
                           np.sqrt(spread)[:, :, None]), axis=2).reshape(SIDE**2, -1)


def contours(path, stain_id, shape):
    h, w = shape
    return [np.round(np.asarray(values[1:], dtype=float).reshape(-1, 2) * (w, h)).astype(np.int32)
            for values in (line.split() for line in path.read_text().splitlines() if line.strip())
            if int(values[0]) == stain_id]


def train_rows(dataset, stain_id):
    rng = np.random.default_rng(42)
    positive, negative = [], []
    crops = 0
    for path in sorted((dataset / "train/images").glob("*.jpg")):
        image = cv2.imread(str(path))
        targets = contours(dataset / "train/labels" / path.with_suffix(".txt").name, stain_id, image.shape[:2])
        proposals = targets or [None]
        for target in proposals[:2]:
            h, w = image.shape[:2]
            if target is None:
                cx, cy = rng.uniform(.2, .8, 2) * (w, h)
                radius = min(w, h) * rng.uniform(.03, .22)
                box = (cx-radius, cy-radius, cx+radius, cy+radius)
            else:
                x, y, width, height = cv2.boundingRect(target)
                center = np.asarray([x+width/2, y+height/2]) + rng.uniform(-.25, .25, 2) * (width, height)
                span = rng.uniform(.35, .95) * np.asarray((width, height)) / 2
                box = [*(center-span), *(center+span)]
            region = crop_region(image, box)
            matrix = features(image, region)
            x1, y1, x2, y2 = region
            local = np.zeros((SIDE, SIDE), dtype=np.uint8)
            if targets:
                for points in targets:
                    points = (points-(x1, y1)) * (SIDE/(x2-x1), SIDE/(y2-y1))
                    cv2.fillPoly(local, [np.rint(points).astype(np.int32)], 1)
            flat = local.ravel()
            for samples, value, count in ((positive, 1, 110), (negative, 0, 90 if targets else 30)):
                available = np.flatnonzero(flat == value)
                if len(available):
                    samples.append(matrix[rng.choice(available, min(len(available), count), replace=False)])
            crops += 1
    available = [np.concatenate(bucket) for bucket in (negative, positive)]
    balance = min(map(len, available))
    matrix = np.concatenate([bucket[rng.choice(len(bucket), balance, replace=False)] for bucket in available])
    labels = np.repeat(np.arange(2, dtype=np.int32), balance)
    return matrix, labels, crops


class StainContour:
    def __init__(self, weights, cutoff):
        self.weights = weights
        self.cutoff = cutoff

    def map(self, image, box):
        region = crop_region(image, box)
        matrix = (features(image, region) - self.weights["mean"]) / self.weights["scale"]
        for index in range(3):
            matrix = cv2.gemm(matrix, self.weights[f"weight_{index}"], 1, None, 0) + self.weights[f"bias_{index}"]
            if index < 2:
                np.maximum(matrix, 0, out=matrix)
        probability = 1 / (1 + np.exp(-np.clip(matrix[:, 0], -30, 30)))
        return region, probability.reshape(SIDE, SIDE)

    def apply(self, detection, region, probability):
        x1, y1, x2, y2 = region
        sx, sy = (x2-x1)/SIDE, (y2-y1)/SIDE
        binary = cv2.morphologyEx((probability >= self.cutoff).astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((3, 3), dtype=np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        left, top, right, bottom = detection["box"]
        left, top = max(0, int((left-x1)/sx)), max(0, int((top-y1)/sy))
        right, bottom = min(SIDE, int(np.ceil((right-x1)/sx))), min(SIDE, int(np.ceil((bottom-y1)/sy)))
        patch = labels[top:bottom, left:right]
        anchors = np.bincount(patch.ravel(), minlength=len(stats))
        anchors[0] = 0
        anchors[(stats[:, 4] < 8) | (stats[:, 4] > SIDE**2*.55)] = 0
        winner = int(anchors.argmax())
        if not patch.size or anchors[winner] / patch.size < .18:
            return detection
        region_mask = (labels == winner).astype(np.uint8)
        rings, _ = cv2.findContours(region_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        polygons = [ring.reshape(-1, 2) * (sx, sy) + (x1, y1)
                    for ring in rings if len(ring) >= 3 and cv2.contourArea(ring) >= 3]
        if not polygons:
            return detection
        points = np.concatenate(polygons)
        return {**detection, "polygons": [polygon.round(2).tolist() for polygon in polygons],
                "box": [*points.min(0).tolist(), *points.max(0).tolist()]}

    def predict(self, image, detection):
        return self.apply(detection, *self.map(image, detection["box"]))


def prediction_sets(dataset, stain_id, detector, split, model, cutoffs):
    frames = {key: [] for key in ("original", *cutoffs)}
    for path in sorted((dataset / split / "images").glob("*.jpg")):
        image = cv2.imread(str(path))
        targets = contours(dataset / split / "labels" / path.with_suffix(".txt").name, stain_id, image.shape[:2])
        expected = []
        for contours_for_instance in targets:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [contours_for_instance], 1)
            box = [*contours_for_instance.min(axis=0), *contours_for_instance.max(axis=0)]
            expected.append((mask, box))
        raw, _ = detector._instances(image, detector.confidence)
        stains = suppress_duplicates([row for row in raw if row["class_name"] == "Stain"])
        frames["original"].append((stains, expected, image.shape[:2]))
        proposals = [model.map(image, row["box"]) for row in stains]
        for cutoff in cutoffs:
            model.cutoff = cutoff
            predicted = suppress_duplicates([model.apply(row, *values) for row, values in zip(stains, proposals)])
            frames[cutoff].append((predicted, expected, image.shape[:2]))
    return frames


def score(frames, geometry):
    true_total, count, measured, overlap = 0, 0, 0, []
    for detections, targets, shape in frames:
        true_total += len(targets)
        count += len(detections)
        if not targets or not detections:
            continue
        boxes = np.asarray([row["box"] for row in detections])
        ious = pairwise_iou(np.asarray([box for _, box in targets]), boxes)
        if geometry == "mask":
            for col, detection in enumerate(detections):
                mask = np.zeros(shape, np.uint8)
                polygons = contour_arrays(detection)
                if polygons:
                    cv2.fillPoly(mask, polygons, 1)
                for row, (target, _) in enumerate(targets):
                    ious[row, col] = cv2.countNonZero(mask & target) / cv2.countNonZero(mask | target)
        claimed = set()
        for col in range(len(detections)):
            options = [(iou, row) for row, iou in enumerate(ious[:, col]) if row not in claimed]
            if options:
                iou, row = max(options)
                if iou >= .5:
                    claimed.add(row)
                    measured += 1
                    overlap.append(iou)
    return {"images": len(frames), "ground_truth": true_total, "predictions": count, "matched": measured,
            "precision": ratio(measured, count), "recall": ratio(measured, true_total),
            "f1": ratio(2*measured, count+true_total), "mean_matched_iou": float(np.mean(overlap)) if overlap else None}


def fit(matrix, labels):
    import torch

    torch.manual_seed(42)
    torch.set_num_threads(2)
    mean, scale = matrix.mean(axis=0), np.maximum(matrix.std(axis=0), 1e-4)
    values = torch.from_numpy((matrix - mean) / scale)
    labels = torch.from_numpy(labels.astype(np.float32))
    layers = [torch.nn.Linear(matrix.shape[1], 32), torch.nn.Linear(32, 16), torch.nn.Linear(16, 1)]
    network = torch.nn.Sequential(layers[0], torch.nn.ReLU(), layers[1], torch.nn.ReLU(), layers[2])
    optimizer = torch.optim.AdamW(network.parameters(), lr=.002)
    criterion = torch.nn.BCEWithLogitsLoss()
    losses = []
    for _ in range(18):
        total = 0
        for batch in torch.randperm(len(values)).split(2048):
            optimizer.zero_grad()
            loss = criterion(network(values[batch]).flatten(), labels[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(values))
    weights = {"mean": mean, "scale": scale}
    for index, layer in enumerate(layers):
        weights[f"weight_{index}"] = layer.weight.detach().numpy().T.copy()
        weights[f"bias_{index}"] = layer.bias.detach().numpy().copy()
    return weights, losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--proposal-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refiner-run", type=Path, help="Reuse a verified pixel network with a different proposal checkpoint.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(42)
    args.output.mkdir(parents=True)
    names = yaml.safe_load((args.dataset / "data.yaml").read_text())["names"]
    stain_id = next(index for index, name in names.items() if name == "Stain")
    dataset_hash = sha256(args.dataset / "audit.json")
    if args.refiner_run is None:
        matrix, labels, crops = train_rows(args.dataset, stain_id)
        weights, losses = fit(matrix, labels)
        samples = len(labels)
    else:
        previous = json.loads((args.refiner_run / "evaluation.json").read_text())
        source = args.refiner_run / "stain-contour.npz"
        if sha256(source) != previous["weights_sha256"] or previous["dataset_audit_sha256"] != dataset_hash:
            raise ValueError("Saved refiner and dataset do not match the evaluation record.")
        with np.load(source, allow_pickle=False) as archive:
            weights = dict(archive)
        losses, crops, samples = (previous[key] for key in ("training_loss", "training_crops", "training_pixels"))
    checkpoint = args.output / "stain-contour.npz"
    np.savez(checkpoint, **weights)
    detector = from_run(args.proposal_run)
    model = StainContour(weights, .5)
    trials = prediction_sets(args.dataset, stain_id, detector, "valid", model, (.45, .55, .65, .75))
    validation = {key: {"box": score(values, "box"), "mask": score(values, "mask")} for key, values in trials.items()}
    cutoff = max((x for x in validation if x != "original"), key=lambda x: (
        validation[x]["mask"]["f1"] or 0, validation[x]["box"]["f1"] or 0,
    ))
    test = {key: {"box": score(values, "box"), "mask": score(values, "mask")}
            for key, values in prediction_sets(args.dataset, stain_id, detector, "test", model, (cutoff,)).items()}
    report = {"architecture": "Supervised pixel MLP stain contour refinement", "weights_sha256": sha256(checkpoint),
              "cutoff": cutoff, "proposal_checkpoint_sha256": detector.checkpoint,
              "proposal_confidence": detector.confidence, "training_crops": crops, "training_pixels": samples,
              "training_loss": losses, "validation": validation, "test": test,
              "dataset_audit_sha256": dataset_hash}
    write_json(args.output / "evaluation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
