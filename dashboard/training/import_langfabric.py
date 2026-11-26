"""Convert LangFabric pixel masks into a separate raw-textile robustness benchmark."""

import argparse
import hashlib
import io
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from .build_expanded import publish_folder, yolo_box
from .fit import write_json

MD5 = "761e2a5d3b1430d22d58f8a37cd8b0aa"
CLASSES = {
    "bad edge": "EdgeDamage", "backfold": "Surface", "broken warp": "BrokenThread",
    "dirty": "Surface", "knot yarn": "Knot", "line": "Weaving", "loose weft": "Weaving",
    "oil stain": "Stain", "repair mark": "Surface", "scratch": "Surface",
    "warp direction defect": "Weaving", "wrong draw": "Weaving",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            parser.error("LangFabric archive differs from the publisher's published MD5.")
    counts, rejected = Counter(), []
    with ZipFile(args.archive) as archive:
        normal = defaultdict(list)
        defective = []
        for name in sorted(archive.namelist()):
            path = PurePosixPath(name)
            if path.suffix.lower() != ".jpg":
                continue
            texture = path.stem.partition("-")[0]
            if path.parent.name == "normal":
                normal[texture].append(path)
            elif path.parent.name == "defect":
                defective.append(path)

        def export():
            for path in defective:
                prompt = archive.read(str(path.with_suffix(".txt"))).decode("utf-8-sig")
                match = re.search(r"regions? of type (.*?), characterized", prompt)
                if not match or match[1] not in CLASSES:
                    rejected.append({"file": str(path), "reason": "unmapped publisher prompt"})
                    continue
                pixels = archive.read(str(path))
                with Image.open(io.BytesIO(pixels)) as image, Image.open(io.BytesIO(
                    archive.read(str(path.with_suffix(".png")))
                )) as mask:
                    image.load()
                    if image.size != mask.size:
                        rejected.append({"file": str(path), "reason": "image and mask dimensions differ"})
                        continue
                    foreground = (np.asarray(mask.convert("L")) > 0).astype(np.uint8)
                    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
                    if count <= 1:
                        rejected.append({"file": str(path), "reason": "no foreground mask"})
                        continue
                    label = CLASSES[match[1]]
                    # Each connected labeled region contributes its own enclosing rectangle.
                    boxes = [(label, yolo_box((x, y, w, h), image.width, image.height))
                             for x, y, w, h, _ in stats[1:]]
                counts[label] += 1
                yield "test", path.stem.partition("-")[0], path.name, str(path), pixels, boxes
            for group, members in sorted(normal.items()):
                # Sample evenly across each named texture to retain variety without dominating the benchmark.
                for path in members[::max(1, len(members) // 16)][:16]:
                    prompt = archive.read(str(path.with_suffix(".txt"))).decode("utf-8-sig")
                    if "defect-free fabric sample" not in prompt:
                        rejected.append({"file": str(path), "reason": "unverified normal"})
                        continue
                    pixels = archive.read(str(path))
                    with Image.open(io.BytesIO(pixels)) as image:
                        image.load()
                    counts["verified_clean"] += 1
                    yield "test", group, path.name, str(path), pixels, []

        publish_folder(args.output, export(), sorted(set(CLASSES.values())))
    write_json(args.output / "audit.json", {
        "source": "https://doi.org/10.6084/m9.figshare.31878400",
        "license": "CC BY 4.0; publisher repository describes research use",
        "archive_md5": MD5, "images_by_class": counts, "rejected": rejected,
        "scope": "Held out from expanded training. Bad edge describes raw fabric damage and does not establish garment hem fraying.",
    })
    print(counts)


if __name__ == "__main__":
    main()
