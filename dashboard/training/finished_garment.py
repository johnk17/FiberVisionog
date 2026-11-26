"""Prepare a thread-only detector from published garment and stitch annotations."""

import argparse
import csv
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image

from .acquire import sha256
from .import_garment_holdout import ARCHIVE_SHA256


def capture_identity(name):
    stem = name.split(".rf.", 1)[0]
    stem = re.sub(r"(?:_augmented_\d+)?_(?:jpg|png)$", "", stem, flags=re.I)
    digits = re.sub(r"\D", "", stem)
    if stem.startswith("IMG_2024") and len(digits) >= 13:
        return digits[-6:], digits[-6:-3]
    if len(digits) == 4:
        return digits, digits[:2]
    return stem, "unknown"


def split_for(group):
    if group in {"111", "122", "02"}:
        return "test"
    if group in {"121", "96"}:
        return "valid"
    return "train"


def targets(annotations, region):
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    rows = []
    for x, y, w, h in annotations:
        if left <= x and top <= y and x + w <= right and y + h <= bottom:
            coords = ((x - left + w/2)/width, (y - top + h/2)/height, w/width, h/height)
            rows.append("0 " + " ".join(f"{v:.9f}" for v in coords))
        elif min(right, x+w) > max(left, x) and min(bottom, y+h) > max(top, y):
            return []
    return rows


def export_garment(archive_path, output):
    if sha256(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Expected the verified Fabric Defect v1 COCO archive.")
    captures = defaultdict(list)
    with ZipFile(archive_path) as archive:
        for original_split in ("train", "valid", "test"):
            coco = json.loads(archive.read(f"{original_split}/_annotations.coco.json"))
            sewing_class = next(row["id"] for row in coco["categories"] if row["name"] == "Sewing_error")
            labels = defaultdict(list)
            for row in coco["annotations"]:
                labels[row["image_id"]].append(row)
            for image in coco["images"]:
                name = image["file_name"]
                capture, group = capture_identity(name)
                annotations = labels[image["id"]]
                if not annotations or any(row["category_id"] != sewing_class for row in annotations):
                    continue
                if group == "unknown" or "_augmented_" in name:
                    continue
                captures[group, capture].append((f"{original_split}/{name}", image, annotations))

        output.mkdir(parents=True)
        with (output / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "group", "publisher_path", "crop"))
            for (group, capture), variants in sorted(captures.items()):
                original, metadata, annotations = min(variants, key=lambda item: item[0])
                data = archive.read(original)
                with Image.open(io.BytesIO(data)) as opened:
                    image = opened.convert("RGB")
                width, height = image.size
                if (width, height) != (metadata["width"], metadata["height"]):
                    raise ValueError(f"Unexpected size for {original}")
                labels = [row["bbox"] for row in annotations]
                if any(min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height for x, y, w, h in labels):
                    raise ValueError(f"Invalid garment annotation for {original}")

                split = split_for(group)
                images, annotations = output / split / "images", output / split / "labels"
                images.mkdir(parents=True, exist_ok=True)
                annotations.mkdir(parents=True, exist_ok=True)
                regions = [(0, 0, width, height)]
                if split == "train":
                    x, y, w, h = labels[0]
                    size = min(width, height, round(max(min(width, height)*.52, max(w, h)*1.6)))
                    left = min(max(0, round(x+w/2 - size/2)), width-size)
                    top = min(max(0, round(y+h/2 - size/2)), height-size)
                    crop = (left, top, left+size, top+size)
                    if crop != regions[0]:
                        regions.append(crop)
                for index, region in enumerate(regions):
                    lines = targets(labels, region)
                    if not lines:
                        continue
                    filename = f"{group}-{capture}-{index}.jpg"
                    if index:
                        image.crop(region).save(images / filename, quality=95)
                    else:
                        (images / filename).write_bytes(data)
                    (annotations / Path(filename).with_suffix(".txt")).write_text("\n".join(lines), encoding="utf-8")
                    writer.writerow((filename, group, original, region))
    (output / "data.yaml").write_text("names: [Sewing error]\n", encoding="utf-8")


def prepare(archive, stitching, output):
    garments = output / "garments"
    export_garment(archive, garments)
    sources = [
        {"id": "garments", "path": "garments", "reference": "https://doi.org/10.17632/y62b4pfyz2.1",
         "license": "CC BY 4.0", "groups": {"file": "groups.csv", "image": "image", "group": "group"},
         "map": {"Sewing error": "ThreadError"}},
        {"id": "stitchingnet", "path": str(stitching.resolve()), "yaml": "data.yaml",
         "reference": "https://doi.org/10.6084/m9.figshare.31222708.v5", "license": "CC BY 4.0",
         "groups": {"file": "groups.csv", "image": "image", "group": "fabric"},
         "verified_empty_annotations": True, "map": {"Thread sagging": "ThreadError", "Broken stitch": "ThreadError"}},
    ]
    (output / "sources.yaml").write_text(yaml.safe_dump({"sources": sources}), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--stitching", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.stitching, args.output)
