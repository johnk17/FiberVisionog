"""Prepare a sequence-disjoint benchmark from the TSFabrics production data."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from .data import CLASSES

SOURCE = "https://doi.org/10.6084/m9.figshare.29573381"
ARCHIVE_MD5 = "0ec5124111b17234b41f529983eb4e98"
LABELS = {
    3: "ThreadError", 4: "Hole", 5: "ThreadError", 6: "Surface",
    7: "Stain", 8: "Weaving", 9: "Stain",
}
NORMAL_TRAIN = {
    "T1_S164_I199", "T1_S164_I36", "T1_S177_I108", "T1_S179_I35",
    "T2_S262_I45", "T2_S287_I184", "T3_S165_I175",
}
VALID = {"T1_S148_I108", "T1_S174_I108", "T2_S287_I185", "T3_S165_I178"}


def selected_frames(rows):
    labels = defaultdict(list)
    for code, adjacent in groupby(rows, key=lambda row: int(row["Label"])):
        frames = [PurePosixPath(row["FileName"]).stem for row in adjacent]
        if code in LABELS:
            labels[code].append(frames[len(frames) // 2])
        else:
            labels[code].extend(frames)
    for code, frames in sorted(labels.items()):
        limit = 12 if code == 1 else 8 if code == 2 else 36
        indices = np.linspace(0, len(frames)-1, min(limit, len(frames)), dtype=int)
        for index in indices:
            yield code, frames[index]


def prepare(archive_path, output):
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError("TSFabrics archive failed the publisher checksum.")
    output.mkdir(parents=True)
    counts = defaultdict(Counter)
    with ZipFile(archive_path) as archive, (output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for metadata in sorted(path for path in archive.namelist() if path.endswith(".csv")):
            sequence = PurePosixPath(metadata).stem
            group = sequence.rsplit("_", 1)[0]
            split = "train" if group in NORMAL_TRAIN else "valid" if group in VALID else "test"
            rows = csv.DictReader(io.StringIO(archive.read(metadata).decode("utf-8-sig")))
            for code, frame in selected_frames(rows):
                if split == "train" and code > 2:
                    raise ValueError(f"Unexpected defect in normal-only training sequence: {sequence}")
                image_name = f"{sequence}-{frame}.jpg"
                image_path = output / split / "images" / image_name
                label_path = output / split / "labels" / Path(image_name).with_suffix(".txt")
                image_path.parent.mkdir(parents=True, exist_ok=True)
                label_path.parent.mkdir(parents=True, exist_ok=True)
                labels = []
                if code in LABELS:
                    mask = archive.read(f"TSfabrics/ANNOTATION/{sequence}/defect/{frame}.png")
                    binary = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_GRAYSCALE)
                    height, width = binary.shape
                    count, _, stats, _ = cv2.connectedComponentsWithStats(binary)
                    for x, y, w, h, area in stats[1:count]:
                        if area >= 8:
                            coords = ((x+w/2)/width, (y+h/2)/height, w/width, h/height)
                            labels.append(f"{CLASSES.index(LABELS[code])} " + " ".join(f"{v:.9f}" for v in coords))
                    if not labels:
                        continue
                    mask_path = output / split / "masks" / f"{sequence}-{frame}.png"
                    mask_path.parent.mkdir(parents=True, exist_ok=True)
                    mask_path.write_bytes(mask)
                raw = archive.read(f"TSfabrics/IMAGE/{sequence}/{frame}.jpeg")
                image_path.write_bytes(raw)
                label_path.write_text("\n".join(labels), encoding="utf-8")
                counts[split][LABELS.get(code, "Clean with cutline" if code == 2 else "Clean")] += 1
                manifest.write(json.dumps({"output": image_path.relative_to(output).as_posix(), "source": "tsfabrics",
                                           "sequence": sequence, "group": group, "label_code": code,
                                           "source_sha256": hashlib.sha256(raw).hexdigest()}) + "\n")
    (output / "data.yaml").write_text(yaml.safe_dump({"train": "train/images", "val": "valid/images",
              "test": "test/images", "names": dict(enumerate(CLASSES))}), encoding="utf-8")
    (output / "audit.json").write_text(json.dumps({"source": SOURCE, "counts": counts,
        "sampling": "Evenly sampled negative frames and one middle frame per contiguous defect episode, capped by sequence and source label.",
        "train_scope": "Normal-only split for the separate anomaly experiment. All sequences were excluded from supervised model fitting.",
        "geometry": "Boxes tightly enclose connected components of the publisher pixel masks with at least eight pixels."}, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.archive, args.output)
