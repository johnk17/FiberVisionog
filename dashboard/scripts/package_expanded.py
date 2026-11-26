"""Package the audited YOLO dataset and training code for a local or Colab GPU."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

from training.acquire import sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="The expanded dataset directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, help="Use a versioned dataset under the expanded directory")
    parser.add_argument("--legacy", type=Path, default=ROOT / "runtime/full-supplied-20261125/dataset")
    parser.add_argument("--incumbent", type=Path, default=ROOT / "runtime/full-supplied-20261125/experiment/frozen-backbone")
    args = parser.parse_args()
    dataset = args.dataset or args.root / "combined-yolo"
    weights = args.root / "raw/yolov8m.pt"
    archive = args.output.resolve()
    if not (dataset / "audit.json").is_file() or not weights.is_file():
        parser.error("The audited dataset and YOLOv8m weights must be present.")
    lineage_path = args.incumbent / "lineage.json"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    with ZipFile(archive, "x", compression=ZIP_STORED) as bundle:
        sources = {
            "combined-yolo": dataset, "loose-thread-benchmark": args.root / "loose-thread-benchmark",
            "legacy/test": args.legacy / "test",
        }
        for prefix, source in sources.items():
            for file in sorted(source.rglob("*")):
                if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".txt", ".json", ".yaml", ".jsonl", ".csv"}:
                    bundle.write(file, prefix + "/" + file.relative_to(source).as_posix())
        for file in sorted((ROOT / "training").glob("*.py")):
            bundle.write(file, "project/training/" + file.name)
        for name in ("backend/provenance.py", "scripts/train_expanded.py", "training/supplied.yaml"):
            bundle.write(ROOT / name, "project/" + name)
        bundle.write(ROOT / "notebooks/expanded-yolov8m-colab.ipynb", "expanded-yolov8m-colab.ipynb")
        bundle.write(weights, "yolov8m.pt")
        for name in ("lineage.json", "frozen-settings.json", lineage["checkpoint"]):
            bundle.write(args.incumbent / name, "incumbent/" + name)
        bundle.writestr("bundle.json", json.dumps({
            "dataset_version": json.loads((dataset / "audit.json").read_text(encoding="utf-8"))["dataset_version"],
            "initial_weights_sha256": sha256(weights),
        }, indent=2))
    with ZipFile(archive) as bundle:
        bad_member = bundle.testzip()
    if bad_member:
        raise IOError(f"Invalid archive member: {bad_member}")
    print(archive, archive.stat().st_size, "bytes", sha256(archive), flush=True)


if __name__ == "__main__":
    main()
