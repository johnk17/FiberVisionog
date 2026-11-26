"""Train and evaluate both scratch models on the audited fabric datasets."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    args.output.mkdir(parents=True)
    for task, size, batch in (("detect", "320", "8"), ("segment", "352", "8")):
        dataset = Path("runtime/data-expansion") / f"{task}-dataset"
        run = args.output / task
        data_arguments = ["--data", str(dataset / "data.yaml"), "--audit", str(dataset / "audit.json")]
        with (args.output / f"{task}.log").open("w", encoding="utf-8") as log:
            def execute(module, arguments):
                subprocess.run(
                    [sys.executable, "-u", "-m", module, *data_arguments, "--device", args.device, *arguments],
                    stdout=log, stderr=subprocess.STDOUT, check=True,
                )

            execute("training.fit", [
                "--output", str(run), "--epochs", str(args.epochs), "--imgsz", size, "--batch", batch,
            ])
            execute("training.assess", ["--run", str(run), "--split", "validation", "--validation-sizes", size, "416"])
            execute("training.assess", ["--run", str(run), "--split", "test"])


if __name__ == "__main__":
    main()
