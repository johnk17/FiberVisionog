"""Summarize the original Roboflow export alongside its prepared split manifest."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from training.fit import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.prepared / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    captures, pixel_hashes = defaultdict(set), defaultdict(set)
    for row in rows:
        captures[row["capture"]].add(row["split"])
        if row["pixel_hash"]:
            pixel_hashes[row["pixel_hash"]].add(row["split"])
    splits = {}
    for split in ("train", "valid", "test"):
        subset = [row for row in rows if row["split"] == split]
        labels = {path.stem for path in (args.source / split / "labels").glob("*.txt")}
        images = {Path(row["path"]).stem for row in subset}
        dimensions, formats, label_types, invalid = Counter(), Counter(), Counter(), Counter()
        for row in subset:
            path = args.source / row["path"]
            if row["exclusion"]:
                invalid[row["exclusion"].partition(":")[0]] += 1
            try:
                with Image.open(path) as image:
                    dimensions[f"{image.width}x{image.height}"] += 1
                    formats[image.format] += 1
            except OSError:
                dimensions["unreadable"] += 1
            label = path.parent.with_name("labels") / path.with_suffix(".txt").name
            if label.is_file():
                lines = [line.split() for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
                if not lines:
                    label_types["empty_files"] += 1
                for values in lines:
                    length = len(values)
                    shape = "box" if length == 5 else "polygon" if length >= 7 and length % 2 else "invalid"
                    label_types[shape] += 1
        splits[split] = {
            "original_images": len(subset), "original_labels": len(labels),
            "missing_labels": sorted(images - labels), "orphan_labels": sorted(labels - images),
            "dimensions": dimensions, "formats": formats, "annotation_rows": label_types,
            "exclusions": invalid,
        }
    retained = [row for row in rows if not row["exclusion"]]
    assert len({row["capture"] for row in retained}) == len(retained)
    assert len({row["pixel_hash"] for row in retained}) == len(retained)
    result = {
        "splits": splits,
        "original_cross_split_capture_ids": sum(len(value) > 1 for value in captures.values()),
        "original_cross_split_exact_pixel_groups": sum(len(value) > 1 for value in pixel_hashes.values()),
        "retained_exact_pixel_and_capture_disjointness": True,
    }
    write_json(args.prepared / "original-inventory.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
