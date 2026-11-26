"""Train two YOLO11n transfer stages on the supplied dataset and select on validation."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from training.acquire import sha256
from training.fit import write_json

ROOT = Path(__file__).resolve().parents[1]
STARTING_DIGEST = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], cwd=ROOT, check=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / "runtime/model-sources/yolo11n.pt")
    parser.add_argument("--feature-epochs", type=int, default=16)
    parser.add_argument("--tune-epochs", type=int, default=12)
    parser.add_argument("--imgsz", type=int, default=288)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.dataset = args.dataset.resolve()
    if not args.dataset.exists():
        run("training.data", "--spec", ROOT / "training/supplied.yaml", "--output", args.dataset)
    data, audit = args.dataset / "data.yaml", args.dataset / "audit.json"
    if {row["id"] for row in load(audit)["sources"]} != {"supplied"}:
        raise ValueError("This experiment requires the audited supplied dataset only.")
    inputs = ["--data", data, "--audit", audit]
    args.output.mkdir(parents=True, exist_ok=True)
    baseline, feature, tuned = (args.output / name for name in ("original", "frozen-backbone", "selective-tuning"))
    if not (baseline / "lineage.json").exists():
        baseline.mkdir(exist_ok=True)
        source = load(ROOT / "records/lineage.json")
        checkpoint = ROOT / "checkpoints/scratch.pt"
        if sha256(checkpoint) != source["checkpoint_sha256"]:
            raise ValueError("The archived baseline checkpoint does not match its lineage.")
        shutil.copyfile(checkpoint, baseline / "scratch.pt")
        write_json(baseline / "lineage.json", {**source, "checkpoint": "scratch.pt"})

    def assess(candidate, split):
        report = candidate / f"{split}.json"
        if report.exists():
            measured = load(report)
            if (measured["dataset_version"] != load(audit)["dataset_version"]
                    or measured["checkpoint_sha256"] != load(candidate / "lineage.json")["checkpoint_sha256"]
                    or measured["settings"]["imgsz"] != args.imgsz):
                raise ValueError(f"Existing {split} results differ from this experiment: {candidate}")
            return
        settings = ["--validation-sizes", args.imgsz] if split == "validation" else []
        reference = ["--reference"] if candidate == baseline else []
        run("training.assess", *inputs, "--run", candidate, "--split", split, *settings, *reference)

    def fit(candidate, weights, digest, origin, epochs, freeze, lr):
        lineage = candidate / "lineage.json"
        if lineage.exists():
            previous = load(lineage)
            expected = {"epochs": epochs, "freeze": freeze, "lr0": lr, "imgsz": args.imgsz}
            if args.batch is not None:
                expected["batch"] = args.batch
            if (previous["initial_checkpoint_sha256"] != digest
                    or previous["dataset_version"] != load(audit)["dataset_version"]
                    or any(previous["config"][key] != value for key, value in expected.items())):
                raise ValueError(f"Existing run uses different training settings: {candidate}")
            if previous["status"] == "completed":
                return
        resume = ["--resume"] if lineage.exists() else []
        batch = ["--batch", args.batch] if args.batch is not None else []
        run("training.fit", *inputs, "--output", candidate, "--weights", weights.resolve(),
            "--weights-sha256", digest, "--weights-source", origin, "--epochs", epochs,
            "--imgsz", args.imgsz, "--freeze", freeze, "--lr", lr, "--warmup-bias-lr", lr,
            *batch, *resume)

    assess(baseline, "validation")
    # YOLO11n layers 0–10 are the backbone. The neck and detection head adapt first.
    fit(feature, args.weights, STARTING_DIGEST, "Ultralytics COCO YOLO11n", args.feature_epochs, 11, .002)
    assess(feature, "validation")
    parent = load(feature / "lineage.json")
    # Keep the first seven layers fixed, allowing deeper backbone features to adapt.
    fit(tuned, feature / parent["checkpoint"], parent["checkpoint_sha256"],
        "Frozen-backbone YOLO11n stage in this experiment", args.tune_epochs, 7, .0005)
    assess(tuned, "validation")

    selection = args.output / "selection.json"
    candidates = {
        candidate.name: load(candidate / "validation.json")["metrics"]
        for candidate in (baseline, feature, tuned)
    }
    selected = max(candidates, key=lambda name: (candidates[name]["mAP50_95"], candidates[name]["mAP50"]))
    decision = {"selected": selected, "criterion": "Validation mAP50–95, then mAP50", "validation": candidates}
    if selection.exists() and load(selection) != decision:
        raise ValueError("The recorded model selection differs from this experiment.")
    write_json(selection, decision)
    for candidate in dict.fromkeys((baseline, args.output / selected)):
        assess(candidate, "test")
    print(json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
