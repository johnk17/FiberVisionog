"""Compare two evaluated checkpoint directories on the protected legacy classes."""

import argparse
import json
from pathlib import Path

import yaml

from .acquire import sha256
from .fit import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--incumbent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    names = ["Cut", "Hole", "Stain", "ThreadError"]
    # Validation's required train/val entries point to the local read-only test crop directory.
    # Model validation below always selects test and never calls train.
    yaml_path = args.output / "legacy-only.yaml"
    yaml_path.write_text(yaml.safe_dump({
        "path": str(args.legacy.resolve()), "train": "test/images", "val": "test/images",
        "test": "test/images", "names": names,
    }), encoding="utf-8")
    results = {}
    for label, directory in (("incumbent", args.incumbent), ("candidate", args.candidate)):
        lineage = json.loads((directory / "lineage.json").read_text())
        settings = json.loads((directory / "frozen-settings.json").read_text())
        checkpoint = directory / lineage["checkpoint"]
        digest = sha256(checkpoint)
        if digest != lineage["checkpoint_sha256"] or digest != settings["checkpoint_sha256"]:
            raise ValueError(f"{label} checkpoint and frozen settings do not match")
        model = YOLO(str(checkpoint.resolve()))
        if [model.names[i] for i in range(len(names))] != names:
            raise ValueError("The first four output classes must match the prior benchmark.")
        metrics = model.val(data=str(yaml_path.resolve()), split="test", classes=list(range(4)),
                            device=args.device, imgsz=settings["imgsz"], batch=4, conf=.001,
                            iou=settings["nms_iou"], max_det=settings["max_det"], plots=True,
                            workers=0, verbose=False, project=str(args.output.resolve()), name=label)
        results[label] = {
            "architecture": lineage.get("architecture"), "checkpoint_sha256": digest,
            "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
            "imgsz": settings["imgsz"], "latency_ms": metrics.speed,
            "per_class_ap50": {names[int(cls)]: float(metrics.box.ap50[index])
                               for index, cls in enumerate(metrics.box.ap_class_index)},
        }
    write_json(args.output / "legacy-comparison.json", results)


if __name__ == "__main__":
    main()
