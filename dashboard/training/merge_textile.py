"""Add reviewed Textile v1 originals to an immutable expanded YOLO release."""

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

from .fit import write_json

LABELS = {
    "uncut thread": "LooseThread", "rawedge": "RawEdge", "open stitch": "OpenStitch",
    "broken stitch": "BrokenStitch", "skip stitch": "SkippedStitch", "fabric hole": "Hole",
    "uneven stitch": "SeamDefect", "down stitch": "SeamDefect", "puckering": "SeamDefect",
}
# Exclude the entire photo where its publisher's annotation is uncertain.
AMBIGUOUS_THREAD_IDS = {85, 134, 148}
SOURCE = "roboflow-textile-v1"
SOURCE_V2 = "roboflow-textile-v2"
# One reviewed representative from each eligible v2-only named capture.
# The remaining variants, ambiguous labels, and a held-out view of an
# already-seen floral garment stay outside the combined dataset.
REVIEWED_V2_IDS = {78, 273, 377, 458, 482, 518, 591, 606}
RELATED_V1 = {
    "blue-floral": {103, 168},
    "white-print": {1, 178},
    "purple-seams": {21, 62, 68, 69, 80, 167},
    "black-white-stripes": {111, 130, 202},
    "orange-geometric-print": {112, 128},
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    """Use the same exact-pixel and thumbnail hashes as the base dataset."""
    with Image.open(path) as original:
        rgb = original.convert("RGB")
        size = rgb.size
        pixel = hashlib.sha256(str(size).encode() + rgb.tobytes()).hexdigest()
        thumb = np.asarray(rgb.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.int16)
    gray = cv2.cvtColor(thumb.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    dct = cv2.dct(gray)[:8, :8].ravel()[1:]
    perceptual = int("".join("1" if a > np.median(dct) else "0" for a in dct), 2)
    return pixel, perceptual, thumb, size


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The released pixels are read-only to training and can be shared on D:.
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def merge(base, output, review, legacy_review, review_v2):
    report = read(review)
    if report["metadata"]["roboflow"]["version"] != 1 or report["metadata"]["roboflow"]["project"] != "textile-defect-datasts":
        raise ValueError("Expected the visually reviewed unaugmented Textile v1 export.")
    raw = Path(report["source"])
    v2 = read(review_v2)
    if v2["metadata"]["roboflow"]["version"] != 2 or v2["metadata"]["roboflow"]["project"] != "textile-defect-datasts":
        raise ValueError("Expected the reviewed Textile v2 export.")
    raw_v2 = Path(v2["source"])
    audit = read(base / "audit.json")
    rows = [json.loads(line) for line in (base / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    accepted = [row for row in rows if not row["exclusion"]]
    exact = {row["pixel_hash"] for row in accepted}
    protected = {fingerprint(path)[0] for path in legacy_review.glob("*.jpg")}
    exact.update(protected)
    thumbs = {}
    per_split = [("test", 0), ("valid", 1), ("train", 2)]
    order = dict(per_split)
    names = audit["class_names"] + ["LooseThread", "RawEdge", "OpenStitch"]
    added, exclusions = defaultdict(Counter), Counter()
    new_rows = []
    related = {image_id: key for key, images in RELATED_V1.items() for image_id in images}
    group_splits = {group: min((row["split"] for row in report["rows"] if row["id"] in ids),
                               key=order.__getitem__) for group, ids in RELATED_V1.items()}
    candidates = [
        {**row, "source_id": SOURCE, "raw": raw, "group": related.get(row["id"], "")}
        for row in report["rows"]
    ] + [
        {**row, "source_id": SOURCE_V2, "raw": raw_v2, "group": ""}
        for row in v2["rows"] if row["id"] in REVIEWED_V2_IDS
    ]
    for candidate in candidates:
        if candidate["group"]:
            candidate["split"] = group_splits[candidate["group"]]
    output.mkdir(parents=True)
    for original in sorted(candidates, key=lambda row: (order[row["split"]], row["source_id"], row["id"])):
        source_id = original["source_id"]
        observed = {item["class"] for item in original["instances"]}
        reason = None
        if source_id == SOURCE and original["id"] in AMBIGUOUS_THREAD_IDS:
            reason = "uncertain uncut-thread geometry after visual review"
        elif not observed or observed - LABELS.keys():
            reason = "unverified clean or partly mapped classes"
        path = original["raw"] / original["relative_image"]
        pixel, phash, thumb, _ = fingerprint(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not reason and pixel in exact:
            reason = "exact pixels match an existing or reserved image"
        if not reason:
            # Protect every existing split. A close match to prior data is excluded
            # rather than moving an established validation or test image.
            for other in accepted:
                if (phash ^ other["perceptual_hash"]).bit_count() > 4:
                    continue
                location = other["output"]
                if location not in thumbs:
                    if not location.startswith(("train/", "valid/", "test/")):
                        raise ValueError("unexpected base dataset path")
                    prior = output if other["source"] in {SOURCE, SOURCE_V2} else base
                    thumbs[location] = fingerprint(prior / location)[2]
                if np.abs(thumb - thumbs[location]).mean() < 3:
                    reason = "near-duplicate of an existing or reserved capture"
                    break
        entry = {"source": source_id, "path": original["relative_image"], "capture": digest,
                 "group": original["group"], "split": original["split"], "digest": digest, "pixel_hash": pixel,
                 "perceptual_hash": phash, "label_hash": "", "clean": False, "segments": [],
                 "polygon_count": 0, "boxes": [], "exclusion": reason, "output": None}
        if reason:
            exclusions[reason] += 1
            new_rows.append(entry)
            continue
        entry["boxes"] = [[LABELS[item["class"]], *item["box"]] for item in original["instances"]]
        entry["polygon_count"] = sum(item["polygon"] is not None for item in original["instances"])
        label_path = path.parent.with_name("labels") / path.with_suffix(".txt").name
        entry["label_hash"] = hashlib.sha256(label_path.read_bytes()).hexdigest()
        split = original["split"]
        relative = f"{split}/images/{source_id}-{digest[:24]}.jpg"
        entry["output"] = relative
        (output / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output / relative)
        destination = output / relative.replace("/images/", "/labels/").replace(".jpg", ".txt")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(f"{names.index(tag)} " + " ".join(f"{v:.9f}" for v in box) + "\n"
                                       for tag, *box in entry["boxes"]), encoding="utf-8")
        added[source_id, split]["images"] += 1
        tags = Counter(box[0] for box in entry["boxes"])
        for tag, count in tags.items():
            audit["counts"][split]["instances"][tag] = audit["counts"][split]["instances"].get(tag, 0) + count
            audit["counts"][split]["images_per_class"][tag] = audit["counts"][split]["images_per_class"].get(tag, 0) + 1
            added[source_id, split][tag] += count
        audit["counts"][split]["accepted"] += 1
        exact.add(pixel)
        thumbs[relative] = thumb
        accepted.append(entry)
        new_rows.append(entry)

    for row in rows:
        if row["exclusion"]:
            continue
        relative = row["output"]
        annotation = str(Path(relative.replace("/images/", "/labels/")).with_suffix(".txt"))
        link(base / relative, output / relative)
        link(base / annotation, output / annotation)
    sources = {SOURCE: report, SOURCE_V2: v2}
    additions = {key: {split: added[key, split] for split, _ in per_split} for key in sources}
    for source_id, inventory in sources.items():
        audit["source_counts"][source_id] = {split: values["images"] for split, values in additions[source_id].items()}
        meta = inventory["metadata"]["roboflow"]
        audit["sources"].append({"id": source_id, "reference": meta["url"], "license": meta["license"], "map": LABELS})
    audit["class_names"] = names
    audit["unsupported_classes"] = [name for name in audit["unsupported_classes"] if name not in names]
    audit["experimental_classes"] = ["LooseThread", "RawEdge", "OpenStitch"]
    audit["base_dataset_version"] = audit["dataset_version"]
    rows.extend(new_rows)
    audit["dataset_version"] = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert not protected & {row["pixel_hash"] for row in accepted}, "Loose-thread benchmark leaked"
    assert len({row["pixel_hash"] for row in accepted}) == len(accepted), "Duplicate image crossed into the release"
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (output / "data.yaml").write_text(yaml.safe_dump({"path": str(output), "train": "train/images",
        "val": "valid/images", "test": "test/images", "names": dict(enumerate(names))}), encoding="utf-8")
    write_json(output / "textile-integration.json", {"added": additions, "excluded": exclusions,
        "reviewed_source_images": len(report["rows"]), "reviewed_v2_ids": sorted(REVIEWED_V2_IDS),
        "manual_related_groups": {key: {"ids": sorted(ids), "split": group_splits[key]}
                                  for key, ids in RELATED_V1.items()},
        "coverage": "Physical garment IDs are unavailable. Exact and near duplicates and identified shared fabrics are checked."})
    with (output / "class-counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        splits = ("train", "valid", "test")
        writer.writerow(["class", *(f"{split}_{key}" for split in splits for key in ("images", "annotations"))])
        for tag in names:
            writer.writerow([tag, *(audit["counts"][split][key].get(tag, 0) for split in splits
                                    for key in ("images_per_class", "instances"))])
    write_json(output / "audit.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--review-v2", type=Path, required=True)
    parser.add_argument("--legacy-loose-images", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base.resolve(), args.output.resolve(), args.review.resolve(), args.legacy_loose_images.resolve(),
          args.review_v2.resolve())


if __name__ == "__main__":
    main()
