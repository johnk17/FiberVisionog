"""Verify the file-level integrity of a prepared YOLO detection dataset."""

import argparse
import json
from collections import Counter
from pathlib import Path, PurePosixPath

import yaml

from .acquire import sha256


def verify_manifest(data, audit):
    config = yaml.safe_load(data.read_text(encoding="utf-8"))
    # Ignore the machine-specific root during identity checks, but require it for file reads.
    root = Path(config.get("path", data.parent))
    if not root.is_absolute():
        root = data.parent / root
    manifest = root / "manifest.jsonl"
    digest = audit.get("manifest_sha256", audit["dataset_version"])
    if sha256(manifest) != digest:
        raise ValueError("Prepared manifest fingerprint mismatch.")
    names = config["names"]
    if isinstance(names, dict):
        names = [names[index] for index in range(len(names))]
    if names != audit["class_names"]:
        raise ValueError("Prepared class order differs from the audited manifest.")
    actual_paths, groups, counts = set(), {}, Counter()
    partitions = {"train": "train", "valid": "val", "test": "test"}
    with manifest.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["output"]:
                continue
            split = row["split"]
            relative = PurePosixPath(row["output"])
            if (relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 3
                    or relative.parts[0] != split or relative.parts[1] != "images"):
                raise ValueError(f"Unexpected manifest image path: {relative}")
            expected_images = root / config[partitions[split]]
            image = root.joinpath(*relative.parts)
            if image.parent != expected_images or image in actual_paths:
                raise ValueError(f"Duplicate or misplaced image: {image}")
            actual_paths.add(image)
            label = image.parent.parent / "labels" / image.with_suffix(".txt").name
            if sha256(image) != row["image_sha256"] or sha256(label) != row["label_sha256"]:
                raise ValueError(f"Prepared image or label hash mismatch: {relative}")
            for field in ("capture_group", "pixel_sha256"):
                key = field, row[field]
                if groups.setdefault(key, split) != split:
                    raise ValueError(f"Cross-split {field}: {row[field]}")
            counts[split] += 1
    for split, key in partitions.items():
        image_dir = root / config[key]
        listed = {path for path in actual_paths if path.parent == image_dir}
        label_names = {path.with_suffix(".txt").name for path in listed}
        disk_labels = {path.name for path in (image_dir.parent / "labels").glob("*.txt")}
        disk_images = {path for path in image_dir.iterdir() if path.is_file()}
        if listed != disk_images or label_names != disk_labels or counts[split] != audit["counts"][split]["accepted"]:
            raise ValueError(f"Prepared image/label files or counts disagree with the manifest: {split}")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    print(json.dumps(verify_manifest(args.data.resolve(), audit), indent=2))


if __name__ == "__main__":
    main()
