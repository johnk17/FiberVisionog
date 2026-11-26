"""Materialize the separate garment sewing-error probe from the publisher's COCO test split."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from .acquire import sha256


ARCHIVE_SHA256 = "7571b4bf09c8350798c9f26822394c298d44c568d512184e90ac1e994c302523"


def prepare(archive_path: Path, output: Path, thread_id: int) -> None:
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Expected the hash-verified Fabric Defect v1 publisher archive.")
    images, labels = output / "images", output / "labels"
    with ZipFile(archive_path) as archive:
        coco = json.loads(archive.read("test/_annotations.coco.json"))
        categories = {row["id"]: row["name"] for row in coco["categories"]}
        boxes = defaultdict(list)
        for annotation in coco["annotations"]:
            boxes[annotation["image_id"]].append(annotation)
        files = defaultdict(list)
        for image in coco["images"]:
            name = image["file_name"]
            if boxes[image["id"]] and all(categories[row["category_id"]] == "Sewing_error" for row in boxes[image["id"]]):
                raw_name = name.split(".rf.", 1)[0]
                capture = re.sub(r"(?:_augmented_\d+)?_(?:jpg|png)$", "", raw_name, flags=re.IGNORECASE)
                files[capture].append(image)

        images.mkdir(parents=True)
        labels.mkdir()
        with (output / "captures.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "capture", "source_class"))
            for capture, group in sorted(files.items()):
                image = min(group, key=lambda item: ("_augmented_" in item["file_name"], item["file_name"]))
                name, width, height = image["file_name"], image["width"], image["height"]
                annotation = []
                for row in boxes[image["id"]]:
                    x, y, w, h = row["bbox"]
                    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                        raise ValueError(f"Out-of-bounds garment annotation: {name}")
                    coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
                    annotation.append(f"{thread_id} " + " ".join(f"{value:.9f}" for value in coords))
                (images / name).write_bytes(archive.read(f"test/{name}"))
                (labels / Path(name).with_suffix(".txt")).write_text("\n".join(annotation), encoding="utf-8")
                writer.writerow((name, capture, "Sewing_error"))
    print(f"Prepared {len(files)} distinct garment captures for the external probe.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--thread-id", type=int, required=True, help="ThreadError index in the compared checkpoints")
    options = parser.parse_args()
    prepare(options.archive, options.output, options.thread_id)
