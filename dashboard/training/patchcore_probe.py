"""Evaluate a bounded PatchCore-style memory bank on grouped TSFabrics line scans."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .fit import write_json
from .texture_anomaly import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    import torch.nn.functional as F
    from ultralytics import YOLO

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    backbone = list(YOLO(str(args.weights.resolve())).model.eval().model)[:7]
    labels = {Path(row["output"]).name: row["label_code"]
              for row in map(json.loads, (args.data / "manifest.jsonl").read_text().splitlines())}

    @torch.inference_mode()
    def features(path):
        pixels = cv2.imread(str(path))
        if pixels is None:
            raise ValueError(f"Unreadable image: {path}")
        rgb = cv2.cvtColor(cv2.resize(pixels, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        state = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
        maps = []
        # Combine local details from the shallower map with a larger receptive field.
        for index, layer in enumerate(backbone):
            state = layer(state)
            if index in (4, 6):
                pooled = F.adaptive_avg_pool2d(F.avg_pool2d(state, 3, 1, 1), (12, 12))
                maps.append(F.normalize(pooled, dim=1))
        return torch.cat(maps, dim=1).flatten(2).squeeze(0).T.contiguous()

    train = sorted((args.data / "train/images").glob("*.jpg"))
    if not train or any(labels[path.name] > 2 for path in train):
        raise ValueError("The memory bank must use publisher-verified clean training captures.")
    rng = np.random.default_rng(42)
    # A deterministic patch sample bounds memory and avoids fitting on test textures.
    bank = torch.cat([features(path)[rng.choice(144, 24, replace=False)] for path in train])
    bank = F.normalize(bank, dim=1)

    def scan(split):
        values, targets, timing = [], [], []
        for path in sorted((args.data / split / "images").glob("*.jpg")):
            start = perf_counter()
            similarities = F.normalize(features(path), dim=1) @ bank.T
            distances = 1 - similarities.max(dim=1).values
            values.append(float(distances.quantile(.99)))
            targets.append(labels[path.name] > 2)
            timing.append((perf_counter() - start) * 1000)
        return np.asarray(values), np.asarray(targets), float(np.mean(timing))

    values, targets, _ = scan("valid")
    validation = max((evaluate(values, targets, cutoff) for cutoff in np.unique(values)),
                     key=lambda row: (row["f1"] or 0, row["precision"] or 0))
    values, targets, latency = scan("test")
    result = {
        "method": "PatchCore-style nearest-neighbor anomaly scoring with frozen YOLO11n features",
        "training_clean_images": len(train), "memory_bank_patches": len(bank),
        "validation": validation, "test": evaluate(values, targets, validation["threshold"]),
        "test_mean_latency_ms": latency,
        "scope": "TSFabrics grouped line-scan image-level probe. It does not measure localization or garment performance.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "patchcore-probe.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
