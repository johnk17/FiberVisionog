"""Convert the official AFID research archives to split-safe YOLO examples."""

import argparse
import csv
import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import yaml
from PIL import Image

from .acquire import sha256

ARCHIVES = {
    "Defect_images": "2153ef691020ce0c6a0acaee2d1de76c75f0784a04b931706de7d5e1df7a1b63",
    "NODefect_images": "4409ca615f069e0b92eaf1bd2058c8a37d9cb983f3aad205e7d69f30816f5664",
    "Mask_images": "2d64486dbb5a2e1aa462b43c0f19e614af5aea6607c11d1a928e4ad9feb558d5",
}
LABELS = {
    "002": "Broken end", "006": "Broken yarn", "010": "Broken pick", "016": "Weft curling",
    "019": "Fuzzyball", "022": "Cut selvage", "023": "Crease", "025": "Warp ball",
    "027": "Knots", "029": "Contamination", "030": "Nep", "036": "Weft crack",
}
NAME = re.compile(r"(\d{4})_(\d{3})_(\d{2})\.png")


def unpack(archives: Path, raw: Path, tar: str) -> None:
    raw.mkdir(parents=True)
    for folder, digest in ARCHIVES.items():
        archive = archives / f"{folder}.7z"
        if sha256(archive) != digest:
            raise ValueError(f"Unexpected AFID archive hash: {archive.name}")
        simple = subprocess.run([tar, "-tf", str(archive)], check=True, capture_output=True, text=True)
        verbose = subprocess.run([tar, "-tvf", str(archive)], check=True, capture_output=True, text=True)
        for entry in simple.stdout.splitlines():
            path = PurePosixPath(entry)
            if path.is_absolute() or ".." in path.parts or "\\" in entry or ":" in entry or path.parts[0] != folder:
                raise ValueError(f"Unsafe AFID member: {entry}")
        if any(line and line[0] not in "-d" for line in verbose.stdout.splitlines()):
            raise ValueError("Unexpected archive member type.")
        subprocess.run([tar, "-xf", str(archive), "-C", str(raw)], check=True)


def import_dataset(archives: Path, output: Path, tar: str) -> None:
    if output.exists():
        raise ValueError("Choose a new AFID output directory.")
    raw = output.with_name(output.name + "-source")
    unpack(archives, raw, tar)
    names = list(LABELS.values())
    output.mkdir(parents=True)
    groups, counts, exclusions = [], Counter(), []
    for folder in ("Defect_images", "NODefect_images"):
        for path in sorted((raw / folder).rglob("*.png")):
            match = NAME.fullmatch(path.name)
            if not match:
                exclusions.append((path.name, "unexpected source filename"))
                continue
            _, code, fabric = match.groups()
            split = {"01": "valid", "03": "test"}.get(fabric, "train")
            with Image.open(path) as source:
                image = source.convert("RGB")
            width, height = image.size
            if code == "000":
                crops = [(width // 4 - 320, width // 4 + 320, []), (3 * width // 4 - 320, 3 * width // 4 + 320, [])]
            else:
                if code not in LABELS:
                    exclusions.append((path.name, "unknown official defect code"))
                    continue
                mask_path = raw / "Mask_images" / f"{path.stem}_mask.png"
                if not mask_path.is_file():
                    exclusions.append((path.name, "missing mask"))
                    continue
                with Image.open(mask_path) as mask_image:
                    mask = (np.asarray(mask_image.convert("L")) > 127).astype(np.uint8)
                if mask.shape != (height, width) or not mask.any():
                    exclusions.append((path.name, "empty or misaligned mask"))
                    continue
                _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
                rectangles = [tuple(int(v) for v in row[:4]) for row in stats[1:]]
                minimum = min(x for x, _, _, _ in rectangles)
                maximum = max(x + w for x, _, w, _ in rectangles)
                crop_width = min(width, max(640, maximum - minimum + 64))
                left = max(0, min(width - crop_width, (minimum + maximum - crop_width) // 2))
                crops = [(left, left + crop_width, rectangles)]
            for left, right, boxes in crops:
                left, right = max(0, left), min(width, right)
                name = f"{path.stem}-x{left}"
                cropped = image.crop((left, 0, right, height))
                images, labels = output / split / "images", output / split / "labels"
                images.mkdir(parents=True, exist_ok=True)
                labels.mkdir(parents=True, exist_ok=True)
                cropped.save(images / f"{name}.jpg", quality=96)
                label_lines = [
                    f"{names.index(LABELS[code])} {(x-left+w/2)/(right-left):.9f} {(y+h/2)/height:.9f} {w/(right-left):.9f} {h/height:.9f}"
                    for x, y, w, h in boxes
                ]
                (labels / f"{name}.txt").write_text("\n".join(label_lines), encoding="utf-8")
                groups.append({"image": f"{name}.jpg", "fabric": fabric, "capture": path.name, "split": split})
                counts[(split, LABELS.get(code, "DefectFree"))] += 1
    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": str(output.resolve()), "train": "train/images", "val": "valid/images",
        "test": "test/images", "names": dict(enumerate(names)),
    }), encoding="utf-8")
    with (output / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("image", "fabric", "capture", "split"))
        writer.writeheader()
        writer.writerows(groups)
    for (split, name), count in sorted(counts.items()):
        print(split, name, count)
    for item in exclusions:
        print("Excluded AFID image", *item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tar", default="tar")
    args = parser.parse_args()
    import_dataset(args.archives, args.output, args.tar)


if __name__ == "__main__":
    main()
