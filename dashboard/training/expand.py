"""Import grouped textile sources and prepare the expanded detection and mask datasets."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml

from .acquire import sha256
from .data import CLASSES, prepare
from .import_garment_holdout import ARCHIVE_SHA256 as GARMENT_SHA

FABRID_SHA = "4944cec7f54ce3f9120ed243ea8c33f3ff3a3d4c39556fd06e7cfe3a5b3a05c3"
BDFD_SHA = "fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539"
FABRID_SESSION = r"(\d{8})_(\d{2})(\d{2})\d{2}"
FABRID_MAP = {
    "Needle Mark Defect": "Surface", "hole Defect": "Hole",
    "missing yarn Defect": "ThreadError", "stain Defect": "Stain",
}
BDFD_MAP = {
    "DropStitch": "ThreadError", "Hole": "Hole", "Horizontal LineMark": "Weaving",
    "Knot": "ThreadError", "Oil Spot": "Stain", "Setup": "Weaving",
    "Slub": "ThreadError", "Vertical LineMark": "Weaving", "Yarn Dust": "Surface",
}
GARMENT_MAP = {"Hole": "Hole", "Color_defect": "Stain", "Sewing_error": "ThreadError"}


def bucket(value):
    return int(hashlib.sha256(value.encode()).hexdigest()[:8], 16) % 100


def split_for(group, salt):
    value = bucket(f"{salt}:{group}")
    return "test" if value < 15 else "valid" if value < 30 else "train"


def config_source(source, path, reference, mapping, **kwargs):
    return {"id": source, "path": str(path.resolve()), "reference": reference,
            "license": "CC BY 4.0", "map": mapping, **kwargs}


def write_split_source(output, rows):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "groups.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "group", "original"))
        for split, group, filename, original, pixels, labels in rows:
            image = output / split / "images" / filename
            label = output / split / "labels" / Path(filename).with_suffix(".txt")
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(pixels)
            label.write_text(labels, encoding="utf-8")
            writer.writerow((filename, group, original))
    (output / "data.yaml").write_text(yaml.safe_dump({"names": list(CLASSES)}), encoding="utf-8")


def fabrid_splits(path):
    groups = defaultdict(Counter)
    with ZipFile(path) as archive:
        for image in sorted(set(archive.namelist())):
            if "/images/" not in image or not image.lower().endswith(".jpg"):
                continue
            date, hour, minute = re.search(FABRID_SESSION, image).groups()
            group = f"{date}-{hour}{int(minute) // 30}"
            labels = archive.read(image.replace("/images/", "/labels/")[:-4] + ".txt").splitlines()
            groups[group].update({row.split()[0].decode() for row in labels if row.strip()} or {"clean"})
    totals = sum(groups.values(), Counter())
    targets = {"train": .70, "valid": .15, "test": .15}

    def allocation(seed):
        return {group: split_for(group, f"fabrid-{seed}") for group in groups}

    def loss(splits):
        counts = {split: Counter() for split in targets}
        for group, split in splits.items():
            counts[split].update(groups[group])
        return sum(
            (counts[split][label] / total - target) ** 2
            for split, target in targets.items() for label, total in totals.items()
        )

    # The labels, rather than model results, balance capture-time groups before fitting.
    return min((allocation(seed) for seed in range(5000)), key=loss)


def garment_rows(archive):
    files = []
    holdouts = {}
    priority = {"train": 0, "valid": 1, "test": 2}
    for split in priority:
        coco = json.loads(archive.read(f"{split}/_annotations.coco.json"))
        names = {item["id"]: item["name"] for item in coco["categories"]}
        labels = defaultdict(list)
        for row in coco["annotations"]:
            labels[row["image_id"]].append((names[row["category_id"]], row["bbox"]))
        for image in coco["images"]:
            name = image["file_name"]
            raw = name.split(".rf.", 1)[0]
            raw = re.sub(r"(?:_augmented_\d+)?_(?:jpe?g|png)$", "", raw, flags=re.I)
            timestamp = re.search(r"(20\d{6})_\d{6}", raw)
            group = timestamp[1] if timestamp else re.sub(r"^.*?(\d{3,}).*$", r"\1", raw)
            current = "test" if group == "20240424" else split
            if priority[current] > priority.get(holdouts.get(group), -1):
                holdouts[group] = current
            files.append((split, group, raw, image, labels[image["id"]]))
    used = set()
    for split, group, raw, image, labels in sorted(
        files, key=lambda row: ("_augmented_" in row[3]["file_name"], -priority[row[0]], row[3]["file_name"]),
    ):
        if split != holdouts[group] or raw in used or not labels or any(name not in GARMENT_MAP for name, _ in labels):
            continue
        name, width, height = image["file_name"], image["width"], image["height"]
        values = []
        for label, (x, y, w, h) in labels:
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                break
            coords = ((x+w/2)/width, (y+h/2)/height, w/width, h/height)
            values.append(f"{CLASSES.index(GARMENT_MAP[label])} " + " ".join(f"{v:.9f}" for v in coords))
        else:
            used.add(raw)
            key = f"{split}/{name}"
            yield split, group, name, key, archive.read(key), "\n".join(values)


def cis_listing(path):
    for image in sorted(path.glob("*/images/*.jpg")):
        stem = image.stem.split(".rf.", 1)[0]
        identity = re.search(r"_(\w{8})_(?:front|back)_", stem, flags=re.I)
        if identity:
            yield image, identity[1].lower(), stem


def cis_rows(roots):
    entries = [list(cis_listing(root)) for root in roots]
    shared = {group for _, group, _ in entries[0]} & {group for _, group, _ in entries[1]}
    reference = [{group for image, group, _ in rows if image.parents[1].name == "valid"} for rows in entries]
    for index, rows in enumerate(entries):
        used = set()
        label_class = CLASSES.index(("Hole", "Stain")[index])
        for image, group, stem in sorted(rows, key=lambda row: (row[0].parents[1].name != "valid", row[0].name)):
            if group in shared or stem in used:
                continue
            original = image.parents[1] / "labels" / image.with_suffix(".txt").name
            if not original.is_file():
                continue
            lines = [line.split(maxsplit=1) for line in original.read_text().splitlines() if line.strip()]
            if not lines or any(len(line) != 2 or line[0] != "0" for line in lines):
                continue
            split = "test" if group in reference[index] else (
                "valid" if bucket(f"cisutac-validate:{group}") < 16 else "train"
            )
            if split == "test" and image.parents[1].name == "train":
                continue
            used.add(stem)
            labels = "\n".join(f"{label_class} {coords}" for _, coords in lines)
            name = f"{('holes', 'spots')[index]}-{image.name}"
            yield split, group, name, image.relative_to(roots[index]).as_posix(), image.read_bytes(), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-dir", type=Path, required=True)
    parser.add_argument("--base-dataset", type=Path, required=True)
    parser.add_argument("--garment-archive", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--task", choices=("detect", "segment"), required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    output = work / f"{args.task}-dataset"
    if output.exists():
        parser.error(f"Dataset already exists: {output}")
    downloads = args.download_dir
    fabrid, bdfd = downloads / "fabrid.zip", downloads / "bdfd9.zip"
    for path, expected in ((fabrid, FABRID_SHA), (bdfd, BDFD_SHA)):
        if sha256(path) != expected:
            raise ValueError(f"Publisher SHA-256 mismatch: {path}")

    group_columns = {"file": "groups.csv", "image": "image", "group": "group"}
    identity = {name: name for name in CLASSES}
    sources = [
        config_source("fabrid", fabrid, "https://doi.org/10.17632/vncdwps24r.3", FABRID_MAP,
                      sha256=FABRID_SHA, yaml="data.yaml", roboflow=True,
                      session_pattern=FABRID_SESSION, group_splits=fabrid_splits(fabrid),
                      verified_empty_annotations=True),
        config_source("bdfd9", bdfd, "https://doi.org/10.17632/z49cc7zvfc.3", BDFD_MAP,
                      sha256=BDFD_SHA, yaml="BDFD9_v3/data.yaml",
                      groups={"file": "BDFD9_v3/dataset_metadata.csv", "image": "filename", "group": "group_id"},
                      verified_empty_annotations=True),
    ]
    if args.task == "segment":
        sources[1].update(label_directory="labels_seg", exclude_column_positive="n_boxes")
    else:
        base_reference = "https://universe.roboflow.com/yolov7-vdg8u/fabric-defect-detection-jdyz3/dataset/2"
        sources.insert(0, config_source("baseline", args.base_dataset, base_reference, identity,
                                        verified_empty_annotations=True,
                                        license="Mixed supplied CC BY 4.0 and AFID research terms"))
        if sha256(args.garment_archive) != GARMENT_SHA:
            raise ValueError("Fabric Defect v1 archive failed the publisher hash check.")
        garment = work / "garment"
        cis = work / "cisutac"
        with ZipFile(args.garment_archive) as archive:
            write_split_source(garment, garment_rows(archive))
        write_split_source(cis, cis_rows([downloads / "cisutac-holes", downloads / "cisutac-spots"]))
        sources.extend([
            config_source("garment", garment, "https://doi.org/10.17632/y62b4pfyz2.1", identity,
                          groups=group_columns),
            config_source("cisutac", cis, "https://huggingface.co/wargoninnovation", identity,
                          groups=group_columns, roboflow=True),
        ])
    spec = work / f"{args.task}-sources.yaml"
    spec.write_text(yaml.safe_dump({"task": args.task, "sources": sources}, sort_keys=False), encoding="utf-8")
    audit = prepare(spec, output)
    print(json.dumps({key: audit[key] for key in ("class_names", "counts", "source_counts")}, indent=2))


if __name__ == "__main__":
    main()
