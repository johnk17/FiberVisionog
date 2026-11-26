"""Prepare the leakage-controlled expansion from verified local publisher archives."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml

from .acquire import sha256
from .data import prepare
from .expand import BDFD_SHA, FABRID_SHA, FABRID_SESSION, fabrid_splits, split_for
from .fit import write_json
from .import_garment_holdout import ARCHIVE_SHA256 as GARMENT_SHA
from .import_stitchingnet import ARCHIVE_SHA256 as STITCH_SHA
from .review_garments import garment_annotations

ROOT = Path(__file__).resolve().parents[1]
STITCHING = {
    "Normal": None, "Skipped stitch": "SkippedStitch", "Broken stitch": "BrokenStitch",
    "Pinched fabric": "SeamDefect", "Crooked seam": "SeamDefect",
    "Thread sagging": "StitchSagging", "Overlapped stitch": "SeamDefect",
}
GARMENT = {"Sewing_error": "SeamDefect", "Hole": "Hole", "Color_defect": "Surface"}
SPLITS = {"train": .70, "valid": .15, "test": .15}


def yolo_box(box, width, height):
    """Normalize a publisher XYWH box against its original image dimensions."""
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError(f"Invalid box {box} in {width}x{height} image")
    return (x + w / 2) / width, (y + h / 2) / height, w / width, h / height


def publish_folder(output, rows, classes):
    """Write YOLO labels, source image bytes and group provenance, preserving raw archives."""
    output.mkdir(parents=True)
    with (output / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "group", "archive_path"))
        for split, group, name, original, image, boxes in rows:
            path = output / split / "images" / name
            label = output / split / "labels" / Path(name).with_suffix(".txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(image)
            label.write_text("".join(f"{classes.index(category)} " +
                " ".join(f"{value:.9f}" for value in box) + "\n" for category, box in boxes), encoding="utf-8")
            writer.writerow((name, group, original))
    (output / "data.yaml").write_text(yaml.safe_dump({"names": classes}), encoding="utf-8")


def fabric_split(counts):
    """Choose held-out fabric families using class proportions before any model is fitted."""
    groups = sorted(counts)
    totals = sum(counts.values(), Counter())
    pairs = list(combinations(groups, 2))
    pair_counts = {pair: sum((counts[g] for g in pair), Counter()) for pair in pairs}

    def loss(pairing):
        valid, test = (pair_counts[pair] for pair in pairing)
        return sum(
            (valid[key] / total - .15) ** 2 + (test[key] / total - .15) ** 2
            + ((total - valid[key] - test[key]) / total - .70) ** 2
            for key, total in totals.items()
        )

    valid, test = min(((a, b) for a in pairs for b in pairs if set(a).isdisjoint(b)), key=loss)
    return {group: "test" if group in test else "valid" if group in valid else "train" for group in groups}


def stitching_source(path, output):
    if sha256(path) != STITCH_SHA:
        raise ValueError("StitchingNet-Seg archive differs from the verified publisher version")
    with ZipFile(path) as archive:
        rows, counts = [], defaultdict(Counter)
        for split in ("train", "val", "test"):
            data = json.loads(archive.read(f"coco_annotations/coco_{split}.json"))
            names = {row["id"]: row["name"] for row in data["categories"]}
            boxes = defaultdict(list)
            for annotation in data["annotations"]:
                boxes[annotation["image_id"]].append((names[annotation["category_id"]], annotation["bbox"]))
            for image in data["images"]:
                relative = PurePosixPath(image["file_name"])
                family, folder, _, name = relative.parts
                subtype = folder.split(". ", 1)[1]
                if subtype not in STITCHING:
                    continue
                category = STITCHING[subtype]
                if bool(boxes[image["id"]]) != bool(category) or any(tag != subtype for tag, _ in boxes[image["id"]]):
                    raise ValueError(f"Publisher class or annotation completeness mismatch: {relative}")
                labels = [(category, yolo_box(box, image["width"], image["height"]))
                          for _, box in boxes[image["id"]]]
                counts[family][category or "clean"] += 1
                rows.append((family, name, f"dataset/{relative}", labels))
        splits = fabric_split(counts)
        classes = sorted(set(STITCHING.values()) - {None})
        publish_folder(output, ((splits[group], group, name, member, archive.read(member), labels)
                               for group, name, member, labels in rows), classes)
    return splits


def garment_group(capture):
    """Keep numbered camera runs together and reserve the May 8 sewing session."""
    digits = re.sub(r"\D", "", capture)
    date = re.search(r"20\d{6}", digits)
    if date:
        return date[0]
    return f"camera-{digits[:2]}" if len(digits) >= 4 else None


def garment_source(path, output, benchmark, evidence):
    if sha256(path) != GARMENT_SHA:
        raise ValueError("Unexpected Mendeley Fabric Defect archive")
    classes = sorted(set(GARMENT.values()))
    with ZipFile(path) as archive:
        rows = garment_annotations(archive, GARMENT)
        rejected = []
        def exported():
            for row in rows:
                group = garment_group(row["capture"])
                if group is None or group == "20240508" or any(tag not in GARMENT for tag, _ in row["boxes"]):
                    continue
                try:
                    labels = [(GARMENT[tag], yolo_box(box, row["width"], row["height"])) for tag, box in row["boxes"]]
                except ValueError as error:
                    rejected.append({"file": row["file"], "reason": str(error)})
                    continue
                path = row["file"]
                yield split_for(group, "garment-session-v1"), group, Path(path).name, path, archive.read(path), labels
        publish_folder(output, exported(), classes)

        review = garment_annotations(archive, ("Sewing_error", "Foreign_yarn"))
        # These existing publisher boxes were visually checked at full size.
        # Each ID represents a different visible loose-tail region within one session.
        verified = {"IMG_20240508_112253", "IMG_20240508_115810"}
        selected = [r for r in review if r["capture"] in verified
                    and all(tag == "Sewing_error" for tag, _ in r["boxes"])]
        if len(selected) != len(verified):
            raise ValueError("The reviewed loose-thread captures changed")
        publish_folder(benchmark, (
            ("test", "20240508", Path(r["file"]).name, r["file"], archive.read(r["file"]),
             [("LooseThread", yolo_box(b, r["width"], r["height"])) for _, b in r["boxes"]])
            for r in selected
        ), ["LooseThread"])
        write_json(evidence, {
            "archive_sha256": GARMENT_SHA, "reviewed_unaugmented_images": len(review),
            "verified_loose_thread_regions": len(selected), "independent_sessions": 1,
            "scope": "Two distinct seam regions from one reserved monochrome capture session.",
            "examples": selected,
            "uncertain_capture": "IMG_20240508_111134, short line near the stitch could be a sagging loop",
            "invalid_coco_records": rejected,
            "excluded": "Foreign yarn is not a loose-thread proxy. Broad sewing boxes may be incomplete or cover seam damage.",
        })


def source(name, path, reference, mapping, license="CC BY 4.0", **options):
    return {"id": name, "path": str(path.resolve()), "reference": reference, "license": license,
            "map": mapping, **options}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    raw, audit, processed = (root / name for name in ("raw", "audit", "processed"))
    for directory in (audit, processed):
        directory.mkdir(parents=True, exist_ok=True)
    garment, stitch = processed / "mendeley-v1", processed / "stitchingnet-seg-v5"
    grouped = {"groups": {"file": "groups.csv", "image": "image", "group": "group"}}
    if not (stitch / "data.yaml").exists():
        groups = stitching_source(raw / "stitchingnet-seg-v5.zip", stitch)
        write_json(audit / "stitch-fabric-splits.json", groups)
    if not (garment / "data.yaml").exists():
        garment_source(raw / "mendeley-fabric-defect-v1.zip", garment, root / "loose-thread-benchmark",
                       audit / "garment-semantic-review.json")
    afid = yaml.safe_load((ROOT / "training/datasets.yaml").read_text())["sources"][1]
    afid.update(path=str(ROOT / "runtime/model-sources/aitex-yolo"), optional=False)
    afid["map"].update({"Broken end": "BrokenThread", "Broken yarn": "BrokenThread",
                       "Broken pick": "BrokenThread", "Knots": "Knot"})
    fabrid = raw / "fabrid-v3.zip"
    sources = [
        source("supplied", ROOT.parent / "data/data",
               "https://universe.roboflow.com/yolov7-vdg8u/fabric-defect-detection-jdyz3/dataset/2",
               {name: name for name in ("Cut", "Hole", "Stain", "ThreadError")}, roboflow=True),
        afid,
        source("stitchingnet-seg", stitch, "https://doi.org/10.6084/m9.figshare.31222708.v5",
               {x: x for x in set(STITCHING.values()) - {None}}, verified_empty_annotations=True, **grouped),
        source("mendeley-garments", garment, "https://doi.org/10.17632/y62b4pfyz2.1",
               {x: x for x in set(GARMENT.values())}, **grouped),
        source("fabrid", fabrid, "https://doi.org/10.17632/vncdwps24r.3",
               {"Needle Mark Defect": "Surface", "hole Defect": "Hole",
                "missing yarn Defect": "BrokenThread", "stain Defect": "Stain"},
               sha256=FABRID_SHA, yaml="data.yaml", roboflow=True, session_pattern=FABRID_SESSION,
               group_splits=fabrid_splits(fabrid), verified_empty_annotations=True),
        source("bdfd9", raw / "bdfd9-v3.zip", "https://doi.org/10.17632/z49cc7zvfc.3",
               {"DropStitch": "BrokenThread", "Hole": "Hole", "Horizontal LineMark": "Weaving",
                "Knot": "Knot", "Oil Spot": "Stain", "Setup": "Weaving", "Slub": "ThreadError",
                "Vertical LineMark": "Weaving", "Yarn Dust": "Surface"},
               sha256=BDFD_SHA, yaml="BDFD9_v3/data.yaml",
               groups={"file": "BDFD9_v3/dataset_metadata.csv", "image": "filename", "group": "group_id"}),
    ]
    spec = audit / "sources.yaml"
    spec.write_text(yaml.safe_dump({
        "task": "detect", "preserve_jpeg": True, "retain_same_split_near": ["stitchingnet-seg"],
        "sources": sources,
    }, sort_keys=False), encoding="utf-8")
    report = prepare(spec, root / "combined-yolo")
    print(json.dumps({"splits": report["counts"], "sources": report["source_counts"]}, indent=2))


if __name__ == "__main__":
    main()
