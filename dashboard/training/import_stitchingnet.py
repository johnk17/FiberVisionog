"""Build a fabric-disjoint StitchingNet-Seg v5 subset for fabric detector training."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml

from .acquire import sha256


ARCHIVE_SHA256 = "b8c61018d9fce67e29ee07680f31b2091d58f72436d59cbfd291b1a73f2d5964"
SUBTYPES = ("Normal", "Skipped stitch", "Broken stitch", "Thread sagging")
HOLDOUTS = {"A": "valid", "B": "test", "C": "test"}


def source_rows(archive: ZipFile) -> dict:
    groups = defaultdict(list)
    paths = set()
    for published_split in ("train", "val", "test"):
        coco = json.loads(archive.read(f"coco_annotations/coco_{published_split}.json"))
        names = {category["id"]: category["name"] for category in coco["categories"]}
        annotations = defaultdict(list)
        for label in coco["annotations"]:
            annotations[label["image_id"]].append((names[label["category_id"]], label["bbox"]))
        for image in coco["images"]:
            relative = PurePosixPath(image["file_name"])
            fabric, label_folder, media, filename = relative.parts
            subtype = label_folder.split(". ", 1)[1]
            if media != "image" or relative in paths:
                raise ValueError(f"Duplicate or unexpected publisher image path: {relative}")
            paths.add(relative)
            if subtype not in SUBTYPES:
                continue
            boxes = annotations[image["id"]]
            requires_boxes = subtype != "Normal"
            if bool(boxes) != requires_boxes or any(name != subtype for name, _ in boxes):
                raise ValueError(f"Inconsistent publisher labels: {relative}")
            width, height = image["width"], image["height"]
            lines = []
            for _, (x, y, w, h) in boxes:
                if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                    raise ValueError(f"Out-of-bounds publisher box: {relative}")
                coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
                lines.append(f"{SUBTYPES.index(subtype)} " + " ".join(f"{value:.9f}" for value in coords))
            groups[fabric, subtype].append((relative, filename, "\n".join(lines), published_split))
    return groups


def prepare(archive_path: Path, base_spec: Path, output: Path, seed: int) -> None:
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Expected the published StitchingNet-Seg v5 archive with the recorded SHA-256.")
    settings = yaml.safe_load(base_spec.read_text(encoding="utf-8"))
    for source in settings["sources"]:
        source["path"] = str((base_spec.parent / source["path"]).resolve())

    counts = defaultdict(Counter)
    rng = random.Random(seed)
    with ZipFile(archive_path) as archive:
        groups = source_rows(archive)
        output.mkdir(parents=True)
        with (output / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "fabric", "subtype", "published_split", "archive_path"))
            for (fabric, subtype), rows in sorted(groups.items()):
                split = HOLDOUTS.get(fabric.partition(".")[0], "train")
                limit = (12 if subtype == "Normal" else 18) if split == "train" else 26
                images = output / split / "images"
                labels = output / split / "labels"
                images.mkdir(parents=True, exist_ok=True)
                labels.mkdir(parents=True, exist_ok=True)
                for relative, filename, annotation, published in rng.sample(sorted(rows), min(limit, len(rows))):
                    (images / filename).write_bytes(archive.read(f"dataset/{relative}"))
                    (labels / PurePosixPath(filename).with_suffix(".txt")).write_text(annotation, encoding="utf-8")
                    writer.writerow((filename, fabric, subtype, published, str(relative)))
                    counts[split][subtype] += 1

    (output / "data.yaml").write_text(yaml.safe_dump({"names": list(SUBTYPES)}), encoding="utf-8")
    settings["sources"].append({
        "id": "stitchingnet", "path": ".", "yaml": "data.yaml",
        "reference": "https://doi.org/10.6084/m9.figshare.31222708.v5", "license": "CC BY 4.0",
        "verified_empty_annotations": True,
        "groups": {"file": "groups.csv", "image": "image", "group": "fabric"},
        "map": {name: "ThreadError" for name in SUBTYPES if name != "Normal"},
    })
    (output / "sources.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--base-spec", type=Path, default=Path("training/datasets.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    prepare(options.archive, options.base_spec, options.output, options.seed)
