"""Fit and evaluate a normal-only patch reconstruction baseline for line-scan fabric."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .assess import ratio
from .fit import write_json


def patches(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unreadable frame: {path}")
    gray = cv2.resize(gray, (400, 320), interpolation=cv2.INTER_AREA).astype(np.float32)
    lighting = cv2.GaussianBlur(gray, (0, 0), 10)
    texture = (gray - lighting) / np.maximum(lighting, 24)
    tiles = np.lib.stride_tricks.sliding_window_view(texture, (12, 12))[::6, ::6]
    return tiles.reshape(-1, 144).copy()


def predict(paths, normal, basis, labels):
    scores, seconds = [], []
    for path in paths:
        start = perf_counter()
        features = patches(path)
        projected = cv2.PCAProject(features, normal, basis)
        residual = features - cv2.PCABackProject(projected, normal, basis)
        error = np.square(residual).mean(axis=1)
        scores.append(float(np.quantile(error, .997)))
        seconds.append(perf_counter() - start)
    return np.asarray(scores), np.asarray([labels[path.name] > 2 for path in paths]), seconds


def evaluate(scores, targets, cutoff):
    predicted = scores >= cutoff
    tp, fp = int((predicted & targets).sum()), int((predicted & ~targets).sum())
    tn, fn = int((~predicted & ~targets).sum()), int((~predicted & targets).sum())
    ranks = targets[np.argsort(-scores)]
    precision_at_rank = np.cumsum(ranks) / np.arange(1, len(ranks)+1)
    return {"threshold": float(cutoff), "images": len(scores), "precision": ratio(tp, tp+fp),
            "recall": ratio(tp, tp+fn), "f1": ratio(2*tp, 2*tp+fp+fn),
            "average_precision": float(precision_at_rank[ranks].mean()) if tp+fn else None,
            "false_positive_rate": ratio(fp, fp+tn), "false_negative_rate": ratio(fn, fn+tp),
            "confusion_labels": ["Clean", "Defective"], "confusion_matrix": [[tn, fp], [fn, tp]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    labels = {}
    with (args.dataset / "manifest.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            labels[Path(row["output"]).name] = row["label_code"]
    train = sorted((args.dataset / "train/images").glob("*.jpg"))
    if not train or any(labels[path.name] > 2 for path in train):
        raise ValueError("The anomaly model must train on verified normal frames.")
    rng = np.random.default_rng(42)
    sample = []
    for path in train:
        features = patches(path)
        sample.append(features[rng.choice(len(features), 96, replace=False)])
    data = np.concatenate(sample)
    valid = sorted((args.dataset / "valid/images").glob("*.jpg"))
    trials = []
    for components in (8, 16, 24):
        normal, basis = cv2.PCACompute(data, None, maxComponents=components)
        scores, targets, _ = predict(valid, normal, basis, labels)
        operating_point = max((evaluate(scores, targets, cutoff) for cutoff in np.unique(scores)),
                              key=lambda row: (row["f1"] or 0, row["precision"] or 0))
        trials.append((operating_point, components, normal, basis))
    selection, components, normal, basis = max(trials, key=lambda row: (row[0]["f1"] or 0, -row[1]))
    np.savez(args.output / "texture-pca.npz", mean=normal, basis=basis, threshold=selection["threshold"])
    test = sorted((args.dataset / "test/images").glob("*.jpg"))
    scores, targets, elapsed = predict(test, normal, basis, labels)
    report = {"architecture": "Clean-patch PCA reconstruction", "training_normal_images": len(train),
              "fitted_patches": len(data), "pca_dimensions": components, "validation": selection,
              "validation_trials": [{**trial, "pca_dimensions": count} for trial, count, _, _ in trials],
              "test": evaluate(scores, targets, selection["threshold"]),
              "test_mean_latency_ms": float(np.mean(elapsed) * 1000),
              "scope": "Binary defect screening on TSFabrics only. Sequences with the same acquisition setting share a split."}
    write_json(args.output / "anomaly-test.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
