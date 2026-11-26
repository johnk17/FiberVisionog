"""Train and evaluate a resumable 640-pixel YOLOv8m experiment on a CUDA machine."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from training.acquire import sha256
from training.fit import write_json

ROOT = Path(__file__).resolve().parents[1]
YOLOV8M_SHA256 = "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"


def invoke(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], cwd=ROOT, check=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--feature-epochs", type=int, default=30)
    parser.add_argument("--tune-epochs", type=int, default=12)
    args = parser.parse_args()
    dataset, weights, output = (path.resolve() for path in (args.dataset, args.weights, args.output))
    import torch
    if not torch.cuda.is_available():
        parser.error("A CUDA-enabled PyTorch environment is required for the full 640px YOLOv8m run.")
    if args.batch < 1 or args.feature_epochs < 1 or args.tune_epochs < 0:
        parser.error("Use a positive batch and feature epoch count, and zero or more fine-tuning epochs.")
    if sha256(weights) != YOLOV8M_SHA256:
        parser.error("Weights must match the verified official yolov8m.pt asset.")
    output.mkdir(parents=True, exist_ok=True)
    audit = dataset / "audit.json"
    source = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    # Relocate Windows paths onto the GPU machine without changing the dataset audit.
    source["path"] = str(dataset)
    portable = output / "data.yaml"
    content = yaml.safe_dump(source)
    if portable.exists() and portable.read_text(encoding="utf-8") != content:
        raise ValueError("Use the same dataset and output paths when resuming.")
    portable.write_text(content, encoding="utf-8")
    inputs = ["--data", portable, "--audit", audit, "--device", "0"]

    def stage(name, parent, digest, origin, epochs, frozen, rate):
        path = output / name
        record = path / "lineage.json"
        if record.exists():
            previous = read(record)
            config = previous["config"]
            if (previous["initial_checkpoint_sha256"] != digest or previous["audit_sha256"] != sha256(audit)
                    or any(config[key] != value for key, value in
                           {"batch": args.batch, "epochs": epochs, "freeze": frozen, "imgsz": 640}.items())):
                raise ValueError(f"Run settings changed for {name}. Choose a fresh output directory.")
        if not record.exists() or previous["status"] != "completed":
            # The matching optimizer checkpoint contains the full epoch state.
            resume = ["--resume"] if record.exists() else []
            invoke("training.fit", *inputs, "--weights", parent, "--weights-sha256", digest,
                   "--weights-source", origin, "--architecture", "yolov8m", "--output", path, "--imgsz", 640, "--batch", args.batch,
                   "--epochs", epochs, "--freeze", frozen, "--lr", rate, "--warmup-bias-lr", rate,
                   "--thin-detail", "--workers", "2", *resume)
        if not (path / "validation.json").exists():
            invoke("training.assess", *inputs, "--run", path, "--split", "validation")
        return path

    feature = stage("feature-extraction", weights, YOLOV8M_SHA256, "Official Ultralytics YOLOv8m COCO",
                    args.feature_epochs, 10, .001)
    candidates = [feature]
    if args.tune_epochs:
        retained = read(feature / "lineage.json")
        candidates.append(stage("selective-tuning", feature / retained["checkpoint"], retained["checkpoint_sha256"],
                                "Audited YOLOv8m feature extraction checkpoint", args.tune_epochs, 7, .00025))
    scores = {path.name: read(path / "validation.json")["metrics"] for path in candidates}
    selected = max(scores, key=lambda name: (scores[name]["mAP50_95"], scores[name]["mAP50"]))
    decision = {"selected": selected, "validation": scores, "dataset_version": read(audit)["dataset_version"]}
    selection = output / "selection.json"
    if selection.exists() and read(selection) != decision:
        raise ValueError("The previous validation selection differs from this experiment.")
    write_json(selection, decision)
    if not (output / selected / "test.json").exists():
        invoke("training.assess", *inputs, "--run", output / selected, "--split", "test")


if __name__ == "__main__":
    main()
