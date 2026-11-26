"""Audit and materialize split-safe YOLO boxes or genuine instance polygons."""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from xml.etree import ElementTree

import cv2
import numpy as np
import yaml
from PIL import Image, ImageOps

from .acquire import sha256
from .fit import write_json

CLASSES = (
    "Cut", "Hole", "Stain", "ThreadError", "Weaving", "Surface",
    "LooseThread", "BrokenThread", "BrokenStitch", "SkippedStitch",
    "StitchSagging", "SeamDefect", "OpenSeam", "FrayedEdge", "Snag", "Knot", "RawEdge", "OpenStitch",
)
SPLITS = {"train": "train", "val": "valid", "valid": "valid", "test": "test"}
PRIORITY = {"test": 0, "valid": 1, "train": 2}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class SourceFiles:
    def __init__(self, path: Path, stack: ExitStack):
        if path.is_dir():
            self.names = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
            self.read = lambda name: (path / name).read_bytes()
        else:
            archive = stack.enter_context(ZipFile(path))
            self.names = {item.filename for item in archive.infolist() if not item.is_dir()}
            self.read = archive.read


@dataclass
class Sample:
    source: str
    path: str
    split: str
    capture: str
    group: str
    digest: str = ""
    pixel_hash: str = ""
    label_hash: str = ""
    boxes: tuple = ()
    segments: tuple = ()
    clean: bool = False
    polygon_count: int = 0
    thumbnail: np.ndarray | None = None
    perceptual_hash: int = 0
    exclusion: str | None = None
    output: str | None = None


def parse_annotations(data: bytes, names: dict, mapping: dict, *, require_segments=False):
    boxes, segments, normal = [], [], False
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        raw_class, *coords = map(float, line.split())
        if not math.isfinite(raw_class) or raw_class != int(raw_class):
            raise ValueError("invalid class ID")
        source_class = names.get(int(raw_class))
        if source_class is None or source_class not in mapping or mapping[source_class] is None:
            raise ValueError(f"unmapped or excluded source label: {source_class}")
        destination_class = mapping[source_class]
        if destination_class == "DefectFree":
            normal = True
            continue
        if destination_class not in CLASSES:
            raise ValueError(f"unknown destination class: {destination_class}")
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
            raise ValueError("annotation outside normalized coordinates")
        if len(coords) == 4:
            if require_segments:
                raise ValueError("box-only instance with no reviewed boundary")
            x, y, width, height = coords
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            xs, ys = coords[::2], coords[1::2]
            x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            width, height = max(xs) - min(xs), max(ys) - min(ys)
            if cv2.contourArea(np.asarray(coords, dtype=np.float32).reshape(-1, 2)) <= 1e-9:
                raise ValueError("degenerate polygon")
            segments.append((destination_class, *coords))
        else:
            raise ValueError("unsupported annotation geometry")
        if width <= 0 or height <= 0 or min(x-width/2, y-height/2) < -1e-6 or max(x+width/2, y+height/2) > 1+1e-6:
            raise ValueError("invalid bounding box")
        boxes.append((destination_class, x, y, width, height))
    if normal and boxes:
        raise ValueError("clean designation conflicts with defect annotations")
    return tuple(dict.fromkeys(boxes)), tuple(dict.fromkeys(segments)), normal


def parse_labels(data: bytes, names: dict, mapping: dict) -> tuple[tuple, bool, int]:
    boxes, segments, normal = parse_annotations(data, names, mapping)
    return boxes, normal, len(segments)


def parse_voc(data: bytes, mapping: dict, size):
    """Translate Pascal VOC's one-based, inclusive box coordinates into YOLO boxes."""
    try:
        root = ElementTree.fromstring(data)
        width, height = (int(root.findtext("size/" + key, "")) for key in ("width", "height"))
        if (width, height) != size or min(width, height) <= 0:
            raise ValueError("Pascal VOC dimensions differ from the source image")
        names, lines = {}, []
        for index, item in enumerate(root.findall("object")):
            names[index] = item.findtext("name")
            x1, y1, x2, y2 = (int(item.findtext("bndbox/" + key, ""))
                              for key in ("xmin", "ymin", "xmax", "ymax"))
            if not (1 <= x1 <= x2 <= width and 1 <= y1 <= y2 <= height):
                raise ValueError("invalid Pascal VOC bounding box")
            x1, y1 = x1 - 1, y1 - 1
            lines.append(f"{index} {(x1+x2)/(2*width)} {(y1+y2)/(2*height)} "
                         f"{(x2-x1)/width} {(y2-y1)/height}")
    except ElementTree.ParseError as error:
        raise ValueError("invalid Pascal VOC XML") from error
    return parse_annotations("\n".join(lines).encode(), names, mapping)


def inventory(files: SourceFiles, spec: dict, task="detect") -> list[Sample]:
    """Decode source images, validate annotations, and preserve capture identifiers."""
    config_path = spec.get("yaml")
    if config_path is None:
        candidates = [name for name in files.names if PurePosixPath(name).name == "data.yaml" and not name.startswith("__MACOSX/")]
        if len(candidates) != 1:
            raise ValueError(f"{spec['id']} requires one data.yaml or a configured yaml path.")
        config_path = candidates[0]
    config = yaml.safe_load(files.read(config_path))
    raw_names = config["names"]
    names = dict(enumerate(raw_names)) if isinstance(raw_names, list) else {int(k): v for k, v in raw_names.items()}
    prefix = PurePosixPath(config_path).parent.parts

    groups = {}
    metadata = {}
    if group_config := spec.get("groups"):
        rows = csv.DictReader(io.StringIO(files.read(group_config["file"]).decode("utf-8-sig")))
        metadata = {PurePosixPath(row[group_config["image"]]).name: row for row in rows}
        groups = {name: row[group_config["group"]].strip() for name, row in metadata.items()}

    result = []
    for file_name in sorted(files.names):
        path = PurePosixPath(file_name)
        parts = path.parts
        if path.name.startswith(".") or parts[:len(prefix)] != prefix or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        tail = parts[len(prefix):]
        if "images" not in tail:
            continue
        split = next((SPLITS[part] for part in tail if part in SPLITS), None)
        if split is None:
            continue
        stem = path.stem.split(".rf.", 1)[0] if spec.get("roboflow") else path.stem
        group = groups.get(path.name) or ""
        if pattern := spec.get("session_pattern"):
            match = re.search(pattern, stem)
            if not match:
                raise ValueError(f"Missing capture timestamp: {file_name}")
            date, hour, minute = match.groups()
            group = f"{date}-{hour}{int(minute) // 30}"
        if reassigned := spec.get("group_splits"):
            split = reassigned[group]
        sample = Sample(spec["id"], file_name, split, stem, group)
        result.append(sample)
        label_parts = list(parts)
        label_parts[len(prefix) + tail.index("images")] = spec.get("label_directory", "labels")
        voc = spec.get("label_format") == "voc"
        label_path = str(PurePosixPath(*label_parts).with_suffix(".xml" if voc else ".txt"))
        try:
            if column := spec.get("exclude_column_positive"):
                if int(metadata[path.name][column]) > 0:
                    raise ValueError("includes publisher boxes without a reviewed contour")
            pixels = files.read(file_name)
            sample.digest = hashlib.sha256(pixels).hexdigest()
            if label_path not in files.names:
                raise ValueError("missing annotation")
            data = files.read(label_path)
            sample.label_hash = hashlib.sha256(data).hexdigest()
            if voc:
                if task == "segment":
                    raise ValueError("Pascal VOC boxes cannot provide segmentation masks")
                with Image.open(io.BytesIO(pixels)) as original:
                    if original.getexif().get(274, 1) != 1:
                        raise ValueError("Pascal VOC images need orientation-normalized annotations")
                    boxes, segments, sample.clean = parse_voc(data, spec["map"], original.size)
            else:
                boxes, segments, sample.clean = parse_annotations(
                    data, names, spec["map"], require_segments=task == "segment",
                )
            sample.boxes, sample.polygon_count = boxes, len(segments)
            if task == "segment":
                sample.segments = segments
            if not sample.boxes and not sample.clean:
                if not spec.get("verified_empty_annotations"):
                    raise ValueError("empty annotation without a verified clean label")
                sample.clean = True
            with Image.open(io.BytesIO(pixels)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                sample.pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                sample.thumbnail = np.asarray(image.resize((32, 32), Image.Resampling.BILINEAR))
            gray = cv2.cvtColor(sample.thumbnail, cv2.COLOR_RGB2GRAY).astype(np.float32)
            coefficients = cv2.dct(gray)[:8, :8].ravel()[1:]
            bits = "".join("1" if v > np.median(coefficients) else "0" for v in coefficients)
            sample.perceptual_hash = int(bits, 2)
        except (OSError, ValueError, OverflowError) as error:
            sample.exclusion = str(error)
    return result


def remove_duplicates(samples: list[Sample], *, retain_same_split_near=()) -> None:
    """Reserve the highest-priority split for each identifiable capture."""
    group_split = {}
    captures, hashes, buckets = set(), set(), defaultdict(list)
    for sample in sorted(samples, key=lambda item: PRIORITY[item.split]):
        if sample.exclusion:
            continue
        key = (sample.source, sample.group)
        if sample.group and group_split.setdefault(key, sample.split) != sample.split:
            sample.exclusion = "capture group reserved for a higher-priority split"
            continue
        capture = (sample.source, sample.capture)
        if capture in captures or sample.pixel_hash in hashes:
            sample.exclusion = "duplicate capture ID or exact pixels"
            continue
        bands = [(index, (sample.perceptual_hash >> (index * 13)) & 8191) for index in range(5)]
        similar = any(
            not (sample.source == earlier.source and sample.source in retain_same_split_near
                     and sample.split == earlier.split)
            and (sample.perceptual_hash ^ earlier.perceptual_hash).bit_count() <= 4
            and np.abs(sample.thumbnail.astype(np.int16) - earlier.thumbnail).mean() < 3.0
            for band in bands for earlier in buckets[band]
        )
        if similar:
            sample.exclusion = "near-duplicate perceptual and RGB thumbnails"
            continue
        captures.add(capture)
        hashes.add(sample.pixel_hash)
        for band in bands:
            buckets[band].append(sample)


def prepare(spec_path: Path, output: Path) -> dict:
    """Write a fresh YOLO dataset and the evidence behind each inclusion decision."""
    settings = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    task = settings.get("task", "detect")
    if task not in ("detect", "segment"):
        raise ValueError("Task must be detect or segment.")
    output = output.resolve()
    if output.exists():
        raise ValueError("Choose a new output directory for each dataset build.")
    samples, sources, omitted = [], {}, []
    with ExitStack() as stack:
        for spec in settings["sources"]:
            path = (spec_path.parent / spec["path"]).resolve()
            if path.is_dir() and path in output.parents:
                raise ValueError("Output must be outside the original image source.")
            if not path.exists():
                if not spec.get("optional"):
                    raise FileNotFoundError(path)
                omitted.append({"source": spec["id"], "reason": f"unavailable: {path}"})
                print(f"Optional source unavailable: {spec['id']} ({path})", flush=True)
                continue
            if spec.get("sha256") and sha256(path) != spec["sha256"]:
                raise ValueError(f"{spec['id']} failed its publisher hash check.")
            files = SourceFiles(path, stack)
            sources[spec["id"]] = (files, spec)
            samples.extend(inventory(files, spec, task))

        remove_duplicates(samples, retain_same_split_near=settings.get("retain_same_split_near", ()))
        limits = settings.get("minimum_instances", {"train": 32, "valid": 8, "test": 8})
        candidates = defaultdict(Counter)
        for sample in samples:
            if not sample.exclusion:
                candidates[sample.split].update(box[0] for box in sample.boxes)
        names = [name for name in CLASSES if all(candidates[split][name] >= minimum for split, minimum in limits.items())]
        if not names:
            raise ValueError("No defect class has enough reviewed examples across the three splits.")
        unsupported = sorted(set(CLASSES) - set(names))
        for sample in samples:
            if not sample.exclusion and any(box[0] in unsupported for box in sample.boxes):
                sample.exclusion = "contains a class excluded for insufficient split support"
        counts = {split: {"accepted": 0, "clean": 0, "instances": Counter(), "images_per_class": Counter()} for split in PRIORITY}
        source_counts = defaultdict(Counter)
        for sample in samples:
            if sample.exclusion:
                continue
            counts[sample.split]["accepted"] += 1
            counts[sample.split]["clean"] += int(sample.clean)
            counts[sample.split]["instances"].update(box[0] for box in sample.boxes)
            counts[sample.split]["images_per_class"].update({box[0] for box in sample.boxes})
            source_counts[sample.source][sample.split] += 1
        if any(counts[split]["instances"][name] < limits[split] for split in limits for name in names):
            raise ValueError("Removing images with unsupported labels invalidated class support. Review the source mappings.")

        for split in PRIORITY:
            for item in ("images", "labels"):
                (output / split / item).mkdir(parents=True, exist_ok=True)
        rows = []
        dimensions = defaultdict(Counter)
        for sample in samples:
            if not sample.exclusion:
                relative = f"{sample.split}/images/{sample.source}-{sample.digest[:24]}.jpg"
                files = sources[sample.source][0]
                pixels = files.read(sample.path)
                with Image.open(io.BytesIO(pixels)) as original:
                    image = ImageOps.exif_transpose(original).convert("RGB")
                    dimensions[sample.source][f"{image.width}x{image.height}"] += 1
                    if settings.get("preserve_jpeg") and original.format == "JPEG" and original.getexif().get(274, 1) == 1:
                        (output / relative).write_bytes(pixels)
                    else:
                        image.thumbnail((960, 960), Image.Resampling.LANCZOS)
                        image.save(output / relative, quality=95)
                label = output / relative.replace("/images/", "/labels/").replace(".jpg", ".txt")
                annotations = sample.segments if task == "segment" else sample.boxes
                label.write_text("".join(f"{names.index(name)} " + " ".join(f"{value:.9f}" for value in coords) + "\n"
                                         for name, *coords in annotations), encoding="utf-8")
                sample.output = relative
            rows.append({key: value for key, value in vars(sample).items() if key != "thumbnail"})

    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    audit = {
        "dataset_version": digest, "class_names": names, "unsupported_classes": unsupported, "task": task,
        "counts": counts, "source_counts": source_counts, "omitted_sources": omitted,
        "sources": [{key: spec[key] for key in ("id", "reference", "license", "map") if key in spec} for _, spec in sources.values()],
        "candidates_before_class_filter": candidates, "minimum_instances": limits,
        "overlap_count": sum(row["exclusion"] is not None and ("duplicate" in row["exclusion"] or "capture group" in row["exclusion"]) for row in rows),
        "policy": "Preserve source split assignments. Check exact pixels, captures, groups, and perceptual overlap in test, validation, then train order.",
        "clean_policy": "Explicit clean labels or a source-level verified empty-annotation convention.",
        "retained_source_dimensions": dimensions,
    }
    (output / "data.yaml").write_text(yaml.safe_dump({
        "path": output.as_posix(), "train": "train/images", "val": "valid/images",
        "test": "test/images", "names": dict(enumerate(names)),
    }), encoding="utf-8")
    write_json(output / "audit.json", audit)
    (output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = prepare(args.spec, args.output)
    print(json.dumps({key: audit[key] for key in ("dataset_version", "class_names", "unsupported_classes", "counts", "omitted_sources")}, indent=2))


if __name__ == "__main__":
    main()
