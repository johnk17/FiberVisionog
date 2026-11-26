"""Continue the FabricMain scratch-trained detector and evaluate its held-out split."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    data = Path("runtime/attached-dataset-20261118")
    parent = data / "records/lineage.json"
    source = json.loads(parent.read_text(encoding="utf-8"))
    dataset = ["--data", str(data / "dataset/data.yaml"), "--audit", str(data / "records/audit.json")]

    subprocess.run([
        sys.executable, "-u", "-m", "training.fit", *dataset,
        "--weights", str(data / "checkpoints/scratch.pt"), "--weights-sha256", source["checkpoint_sha256"],
        "--weights-source", "FabricMain YOLOv8n scratch run (36 epochs)", "--scratch-parent", str(parent),
        "--output", str(args.output), "--epochs", str(args.epochs), "--imgsz", "224", "--batch", "8",
        "--freeze", "0", "--lr", "0.0008", "--warmup-bias-lr", "0.0008", "--threads", "3",
    ], check=True)
    for split in ("validation", "test"):
        sizes = ["--validation-sizes", "192", "224"] if split == "validation" else []
        subprocess.run([
            sys.executable, "-u", "-m", "training.assess", *dataset,
            "--run", str(args.output), "--split", split, *sizes,
        ], check=True)


if __name__ == "__main__":
    main()
