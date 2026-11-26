"""Append annotated Fabric Defects v4 captures to the prior audited release."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from .fit import write_json
from .merge_textile import fingerprint, link, read

SOURCE = "roboflow-fabric-defects-v4"
LABELS = {
    "loose-thread": "LooseThread", "hole": "Hole", "knots": "Knot",
    "MissPick": "Weaving", "Weft-bar-Warp-bar": "Weaving", "slub": "ThreadError",
    "Crease": "Surface", "Abrasion-marks-discolouration": "Surface",
    "misprinting": "Surface", "piling": "Surface", "Snag": "Snag",
    "Open-seam": "OpenSeam", "Skip-stitch": "SkippedStitch",
    "seam-puckering": "SeamDefect", "Damaged-Selvedge": "DamagedSelvedge",
}
# Use only the specific exports whose loose-strand boxes were checked visually.
# A publisher name alone does not establish that embroidered yarn is loose.
REVIEWED = {
    "20240308_134112_jpg": 1536, "20240308_092724_jpg": 3268,
    "IMG-20240205-WA0316_jpg": 3396, "IMG-20240205-WA0096_jpg": 2016,
    "IMG-20240308-WA0072_jpg": 2946, "IMG-20240205-WA0356_jpg": 3405,
    "20240204_143415_jpg": 237, "20240204_085842_jpg": 42,
    "20240208_132338_jpg": 3241, "20240209_092628_jpg": 3260,
    "20240209_083956_jpg": 3256, "20240310_131902_jpg": 3322,
}
OUTSIDE_EDGE = {"20240204_143415_jpg", "20240209_092628_jpg"}
HELD_DATES = {"20240208": "test", "20240310": "test", "20240209": "valid"}
SPLITS = {"test": 0, "valid": 1, "train": 2}


def merge(base, release, report_path, external):
    """Keep older splits intact, group v4 capture sessions, and reject mixed uncertain labels."""
    report = read(report_path)
    meta = report["metadata"]["roboflow"]
    if (meta["project"], meta["version"]) != ("fabric-defects-77bcs", 4):
        raise ValueError("Expected Fabric Defects v4.")
    raw = Path(report["source"])
    audit = read(base / "audit.json")
    prior = list(map(json.loads, (base / "manifest.jsonl").read_text(encoding="utf-8").splitlines()))
    history = [row for row in prior if row["exclusion"] is None]
    external_pixels = {fingerprint(p)[0] for p in external.glob("*.jpg")}
    exact = {row["pixel_hash"] for row in history} | external_pixels
    image_groups, partitions = defaultdict(list), {}
    for row in report["rows"]:
        capture = row["capture"]
        image_groups[capture].append(row)
        date = re.search(r"2024\d{4}", capture)
        group = date[0] if date else "undated"
        partitions[capture] = (HELD_DATES.get(group, "train"), group)
    picked, rejected = [], Counter()
    for capture, versions in image_groups.items():
        split, group = partitions[capture]
        usable = [r for r in versions if split == "train" or r["split"] == "valid"]
        if any(b["class"] == "loose-thread" for row in versions for b in row["instances"]):
            usable = [row for row in usable if row["id"] == REVIEWED.get(capture)]
            if not usable:
                rejected["unreviewed or ambiguous loose-thread capture"] += 1
                continue
        if not usable:
            rejected["augmented variants excluded from held-out sessions"] += 1
            continue
        row = min(usable, key=lambda r: (r["split"] != "valid", -len(r["instances"]), r["relative_image"]))
        target = {item["class"] for item in row["instances"]}
        if not target or target - LABELS.keys():
            rejected["unverified clean or partially mapped annotations"] += 1
            continue
        picked.append((split, group, row))
    names = audit["class_names"] + sorted({LABELS[b["class"]] for _, _, r in picked for b in r["instances"]}
                                         - set(audit["class_names"]))
    release.mkdir(parents=True)
    added, rows, thumbnails, verified = defaultdict(Counter), [], {}, []
    for split, group, row in sorted(picked, key=lambda x: (SPLITS[x[0]], x[2]["relative_image"])):
        source = raw / row["relative_image"]
        pixel, phash, thumb, _ = fingerprint(source)
        if pixel in exact:
            rejected["exact duplicate"] += 1
            continue
        duplicate = False
        for old in history:
            if (phash ^ old["perceptual_hash"]).bit_count() > 4:
                continue
            location = old["output"]
            if location not in thumbnails:
                thumbnails[location] = fingerprint((release if old["source"] == SOURCE else base) / location)[2]
            if np.abs(thumb - thumbnails[location]).mean() < 3:
                duplicate = True
                break
        if duplicate:
            rejected["perceptual match requiring exclusion"] += 1
            continue
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        label = source.parent.with_name("labels") / source.with_suffix(".txt").name
        relative = f"{split}/images/{SOURCE}-{digest[:24]}.jpg"
        boxes = [[LABELS[b["class"]], *b["box"]] for b in row["instances"]]
        image = release / relative
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, image)
        destination = image.parent.with_name("labels") / image.with_suffix(".txt").name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(f"{names.index(tag)} " + " ".join(f"{v:.9f}" for v in box) + "\n"
                                       for tag, *box in boxes), encoding="utf-8")
        entry = dict(source=SOURCE, path=row["relative_image"], capture=row["capture"], group=group,
                     split=split, digest=digest, pixel_hash=pixel, perceptual_hash=phash,
                     label_hash=hashlib.sha256(label.read_bytes()).hexdigest(), clean=False, boxes=boxes,
                     segments=[], polygon_count=sum(b["polygon"] is not None for b in row["instances"]),
                     exclusion=None, output=relative)
        exact.add(pixel)
        thumbnails[relative] = thumb
        rows.append(entry)
        history.append(entry)
        added[split]["images"] += 1
        count = Counter(b[0] for b in boxes)
        for tag, n in count.items():
            for field, value in (("instances", n), ("images_per_class", 1)):
                counts = audit["counts"][split][field]
                counts[tag] = counts.get(tag, 0) + value
            added[split][tag] += n
        audit["counts"][split]["accepted"] += 1
        if count["LooseThread"]:
            verified.append(dict(capture=row["capture"], split=split, annotations=count["LooseThread"],
                                 outside_boundary=row["capture"] in OUTSIDE_EDGE, output=relative))

    for row in prior:
        if row["exclusion"] is None:
            relative = row["output"]
            label = Path(relative.replace("/images/", "/labels/")).with_suffix(".txt")
            link(base / relative, release / relative)
            link(base / label, release / label)
    assert not external_pixels & {row["pixel_hash"] for row in history}
    assert len({row["pixel_hash"] for row in history}) == len(history)
    audit["base_dataset_version"] = audit["dataset_version"]
    prior.extend(rows)
    audit["dataset_version"] = hashlib.sha256(json.dumps(prior, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    audit["class_names"] = names
    audit["unsupported_classes"] = sorted(set(audit["unsupported_classes"]) - set(names))
    audit["source_counts"][SOURCE] = {split: added[split]["images"] for split in SPLITS}
    audit["sources"].append(dict(id=SOURCE, reference=meta["url"], license=meta["license"], map=LABELS))
    (release / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prior), encoding="utf-8")
    (release / "data.yaml").write_text(yaml.safe_dump(dict(path=str(release), train="train/images",
        val="valid/images", test="test/images", names=dict(enumerate(names)))), encoding="utf-8")
    with (release / "class-counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *(f"{s}_{k}" for s in ("train", "valid", "test") for k in ("images", "annotations"))])
        for tag in names:
            writer.writerow([tag, *(audit["counts"][s][k].get(tag, 0) for s in ("train", "valid", "test")
                                    for k in ("images_per_class", "instances"))])
    write_json(release / "v4-integration.json", dict(publisher_files=len(report["rows"]) + len(report["invalid"]),
        valid_files=len(report["rows"]), capture_names=len(image_groups), added=added, excluded_captures=rejected,
        held_out_dates=HELD_DATES, verified_loose_thread=verified, no_exact_duplicates=True))
    write_json(release / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "output", "review", "external"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    merge(args.base.resolve(), args.output.resolve(), args.review.resolve(), args.external.resolve())
