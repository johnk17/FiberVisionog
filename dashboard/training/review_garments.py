"""Make review sheets from original garment captures and their publisher boxes."""

import argparse
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageOps

from .fit import write_json


def garment_annotations(archive, classes):
    """Prefer one unaugmented export per capture and retain its existing labels."""
    captures = {}
    for split in ("test", "valid", "train"):
        coco = json.loads(archive.read(f"{split}/_annotations.coco.json"))
        names = {row["id"]: row["name"] for row in coco["categories"]}
        labels = defaultdict(list)
        for row in coco["annotations"]:
            labels[row["image_id"]].append([names[row["category_id"]], row["bbox"]])
        for image in coco["images"]:
            name = image["file_name"]
            if "_augmented_" in name or not any(label[0] in classes for label in labels[image["id"]]):
                continue
            capture = re.sub(r"_(?:jpe?g|png)$", "", name.split(".rf.", 1)[0], flags=re.I)
            captures.setdefault(capture.casefold(), {
                "file": f"{split}/{name}", "capture": capture, "split": split,
                "width": image["width"], "height": image["height"], "boxes": labels[image["id"]],
            })
    return sorted(captures.values(), key=lambda row: (row["split"], row["capture"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", nargs="+", default=["Sewing_error", "Foreign_yarn"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        rows = garment_annotations(archive, args.classes)
        for index, row in enumerate(rows):
            row["id"] = index
        write_json(args.output / "garment-index.json", {"rows": rows})
        for start in range(0, len(rows), 30):
            sheet = Image.new("RGB", (1100, 1020), "#15201c")
            draw = ImageDraw.Draw(sheet)
            for n, row in enumerate(rows[start:start + 30]):
                left, top = n % 5 * 220, n // 5 * 170
                with Image.open(io.BytesIO(archive.read(row["file"]))) as image:
                    thumbnail = ImageOps.contain(image.convert("RGB"), (210, 145))
                sheet.paste(thumbnail, (left, top + 19))
                sx, sy = thumbnail.width / row["width"], thumbnail.height / row["height"]
                tag = f'{row["id"]} {row["split"]} {row["boxes"][0][0]}'
                draw.text((left + 2, top + 2), tag, fill="white")
                for label, (x, y, width, height) in row["boxes"]:
                    color = "#8dedba" if label == "Sewing_error" else "#ffc187"
                    draw.rectangle((left+x*sx, top+19+y*sy, left+(x+width)*sx, top+19+(y+height)*sy),
                                   outline=color, width=2)
            sheet.save(args.output / f"garments-{start:03}.jpg", quality=92)
        print(f"{len(rows)} distinct unaugmented review candidates")


if __name__ == "__main__":
    main()
