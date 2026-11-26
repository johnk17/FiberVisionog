"""Validate mixed YOLO boxes and polygons and render publisher-label review sheets."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

from .data import CLASSES, parse_annotations
from .fit import write_json

FOCUS = ("uncut thread", "rawedge", "open stitch", "skip stitch", "broken stitch",
         "loose tension stitch", "fabric hole")


def audit(source):
    meta = yaml.safe_load((source / "data.yaml").read_text())
    names = dict(enumerate(meta["names"]))
    rows, invalid, counts = [], [], {}
    # Reuse the existing geometry validator with a temporary class name. The
    # publisher's original class and polygon coordinates remain in the audit.
    for split in ("train", "valid", "test"):
        images = sorted(p for p in (source / split / "images").glob("*") if p.is_file())
        labels = {p.stem for p in (source / split / "labels").glob("*.txt")}
        boxes, image_counts, kinds = Counter(), Counter(), Counter()
        for path in images:
            try:
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                    thumb = np.asarray(ImageOps.grayscale(rgb).resize((32, 32)), dtype=np.float32)
                    coeff = cv2.dct(thumb)[:8, :8].ravel()[1:]
                    perceptual = int("".join("1" if c > np.median(coeff) else "0" for c in coeff), 2)
                label = path.parent.with_name("labels") / path.with_suffix(".txt").name
                instances = []
                for line in label.read_text().splitlines():
                    if not line.strip():
                        continue
                    class_number, *coords = map(float, line.split())
                    tag = names.get(class_number)
                    if tag is None:
                        raise ValueError("invalid publisher class index")
                    validated, _, _ = parse_annotations(
                        ("0 " + " ".join(map(str, coords))).encode(), {0: tag}, {tag: CLASSES[0]})
                    instances.append({"class": tag, "box": validated[0][1:],
                                      "polygon": coords if len(coords) > 4 else None})
                rows.append({"id": len(rows), "relative_image": path.relative_to(source).as_posix(),
                             "capture": path.stem.split(".rf.", 1)[0], "split": split,
                             "pixel_sha256": digest, "perceptual_hash": perceptual, "instances": instances})
                boxes.update(item["class"] for item in instances)
                image_counts.update({item["class"] for item in instances})
                kinds.update("polygon" if item["polygon"] else "box" for item in instances)
            except (OSError, ValueError, OverflowError) as error:
                invalid.append({"file": path.relative_to(source).as_posix(), "reason": str(error)})
        counts[split] = {"images": len(images), "labels": len(labels),
                         "orphan_labels": sorted(labels - {p.stem for p in images}),
                         "annotations": {name: boxes[name] for name in names.values()},
                         "images_per_class": dict(image_counts), "annotation_formats": dict(kinds)}
    return {"source": str(source), "metadata": meta, "rows": rows, "counts": counts, "invalid": invalid}


def sheets(report, output):
    source = Path(report["source"])
    for tag in FOCUS:
        rows = [row for row in report["rows"] if any(item["class"] == tag for item in row["instances"])]
        for start in range(0, len(rows), 18):
            page = Image.new("RGB", (1104, 1182), "#15251d")
            draw = ImageDraw.Draw(page)
            for index, row in enumerate(rows[start:start + 18]):
                with Image.open(source / row["relative_image"]) as image:
                    thumb = ImageOps.contain(image.convert("RGB"), (180, 358))
                x, y = index % 6 * 184, index // 6 * 394
                page.paste(thumb, (x, y + 18))
                draw.text((x + 3, y + 1), f"{row['id']} {row['split']}", fill="white")
                for item in row["instances"]:
                    if item["class"] != tag:
                        continue
                    points = item["polygon"]
                    if points:
                        vertices = [(x + a * thumb.width, y + 18 + b * thumb.height)
                                    for a, b in zip(points[::2], points[1::2])]
                        draw.line([*vertices, vertices[0]], fill="#70ffb0", width=2)
                    else:
                        a, b, w, h = item["box"]
                        draw.rectangle((x+(a-w/2)*thumb.width,y+18+(b-h/2)*thumb.height,
                                        x+(a+w/2)*thumb.width,y+18+(b+h/2)*thumb.height),
                                       outline="#70ffb0", width=2)
            page.save(output / f"{tag.replace(' ', '-')}-{start:03}.jpg", quality=93)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for directory in args.source:
        report = audit(directory.resolve())
        version = report["metadata"]["roboflow"]["version"]
        project = report["metadata"]["roboflow"]["project"]
        prefix = "textile" if project == "textile-defect-datasts" else project
        write_json(args.output / f"{prefix}-v{version}-audit.json", report)
        if version == 1:
            sheets(report, args.output)
        totals = sum((Counter(s["annotations"]) for s in report["counts"].values()), Counter())
        print(json.dumps({"version": version, "valid_images": len(report["rows"]),
                          "invalid_images": len(report["invalid"]), "counts": totals}, indent=2))


if __name__ == "__main__":
    main()
