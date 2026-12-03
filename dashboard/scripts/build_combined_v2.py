"""Extend Combined V1 with explicitly reviewed local captures and preserve its benchmarks."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

import numpy as np
from PIL import Image
import yaml

from build_combined_v1 import (
    FABRID_MAP, NAMES, ROOT, WEIGHTS_SHA, archive_paths, box, describe_record,
    dump, file_sha, label_bytes, matches, sha, signature, verify_combined, zip_label,
)


RUNTIME = ROOT / "dashboard/runtime"
RAW = ROOT / "data/expanded/raw"
V1_SHA = "ea3a2e5b09d9b888516fc64f1831310f3ec60c8684cbcb599a75376b999bae59"
BDFD_SHA = "fe07759078d138b87d0f7fd5511476f4efc4f985095741daa60f83af9139a539"
TS_MANIFEST = RUNTIME / "data-expansion/tsfabrics-probe/manifest.jsonl"
OUTPUT = RUNTIME / "combined-v2"
BDFD_PATH = RAW / "bdfd9-v3.zip"
TS_PATH = RAW / "tsfabrics.zip"
REVIEW = ROOT / "docs/fabrid-accuracy/combined-v2-review.json"
ARCHIVE_NAME = "fibervision-combined-v2.zip"
BDFD_MAP = {"Hole": (1, 1), "Oil Spot": (4, 2), "DropStitch": (0, 3)}
TS_MD5 = "0ec5124111b17234b41f529983eb4e98"
SOURCES = """# Combined V2 source additions

BDFD9 v3 by Prious Chandra Nath and coauthors, CC BY 4.0.
https://data.mendeley.com/datasets/z49cc7zvfc/3
TSFabrics by Yan-Qin Ni, Pei-Kai Huang, Wei-Jen Wang, Deron Liang and Chia-Yu Lin, CC BY 4.0.
https://doi.org/10.6084/m9.figshare.29573381
Changes include reviewed class remapping, native-pixel image selection, empty detection labels
for publisher normal-without-cutline frames, and manual boxes for reviewed factory images.
The Combined V1 source credits are retained in SOURCES.md.
"""


def read_jsonl(payload):
    return [json.loads(line) for line in payload.splitlines() if line.strip()]


def original_identity(row):
    stem = re.sub(r"_(webp|jpg|jpeg|png)$", "", row["original_filename"].lower().split(".rf.")[0])
    variant = re.fullmatch(r"(img_\d{4})(?:_\d+)?", stem)
    return row["factory_id"], row["device"], variant[1] if variant else stem


def bdfd_reservations(archive):
    metadata = list(csv.DictReader(io.StringIO(archive.read("BDFD9_v3/dataset_metadata.csv").decode("utf-8-sig"))))
    if len({r["filename"] for r in metadata}) != len(metadata):
        raise ValueError("Ambiguous BDFD9 file identity")
    local_reserved = set()
    local_paths = set()
    for name in ("detail", "detect", "segment"):
        manifest = RUNTIME / f"data-expansion/{name}-dataset/manifest.jsonl"
        for row in read_jsonl(manifest.read_bytes()):
            if row["source"] == "bdfd9" and row["split"] != "train":
                local_reserved.add(row["group"])
                local_paths.add(row["path"])
    reserved = [r for r in metadata if r["split"] != "train" or r["group_id"] in local_reserved
                or f'BDFD9_v3/{r["split"]}/images/{r["filename"]}' in local_paths]
    return metadata, reserved


def bdfd_candidates(archive):
    metadata, reserved = bdfd_reservations(archive)
    blocked_ids = {r["group_id"] for r in reserved}
    blocked_stems = {original_identity(r) for r in reserved}
    native_names = yaml.safe_load(archive.read("BDFD9_v3/data.yaml"))["names"]
    if any(native_names[source_id] != native for native, (source_id, _) in BDFD_MAP.items()):
        raise ValueError("Unexpected BDFD9 class order")
    allowed = {}
    counters = Counter()
    for row in metadata:
        native = row["classes"]
        if row["split"] != "train" or (native not in BDFD_MAP and row["is_background"] != "1"):
            continue
        counters[f"{native} official train"] += 1
        if row["group_id"] in blocked_ids or original_identity(row) in blocked_stems:
            counters[f"{native} overlaps reserved group or original stem"] += 1
            continue
        name = row["filename"]
        image = f"BDFD9_v3/train/images/{name}"
        labels = "BDFD9_v3/train/labels/" + PurePosixPath(name).with_suffix(".txt").name
        # DropStitch survives to review only. Every admitted file must show a physical interruption.
        native_id, target = BDFD_MAP.get(native, (None, None))
        mapping = {native_id: target} if native else {}
        annotations = zip_label(archive.read(labels), mapping)
        if len(annotations) != int(row["n_instances"]) or bool(annotations) == (row["is_background"] == "1"):
            raise ValueError(f"BDFD9 metadata differs from annotations: {name}")
        allowed[name] = {**row, "path": image, "label_path": labels,
                         "provisional_target": target, "boxes": [(cat, box(p).tolist()) for cat,p in annotations]}
    return allowed, dict(counters), reserved


def ts_candidates(archive):
    records = read_jsonl(TS_MANIFEST.read_bytes())
    remembered = {r["group"] for r in records if r["output"].split("/")[0] == "train"}
    reserved = {r["group"] for r in records if r["output"].split("/")[0] != "train"}
    members = set(archive.namelist())
    allowed = {}
    for member in sorted(n for n in members if n.endswith(".csv") and "/CSV/" in n):
        seq = PurePosixPath(member).stem
        group = seq.rsplit("_", 1)[0]
        if group not in remembered or group in reserved:
            continue
        names = [r["FileName"] for r in csv.DictReader(io.StringIO(archive.read(member).decode("utf-8-sig")))
                 if r["Label"] == "1"]
        if not names:
            continue
        # Three widely separated frames for review. Only one per approved acquisition group enters V2.
        for fraction in (.2, .5, .8):
            frame = PurePosixPath(names[round(fraction * (len(names)-1))]).stem
            image = f"TSfabrics/IMAGE/{seq}/{frame}.jpeg"
            if image not in members:
                raise FileNotFoundError(image)
            if any(f"TSfabrics/ANNOTATION/{seq}/{kind}/{frame}.png" in members for kind in ("cutline", "defect")):
                raise ValueError(f"Clean TS frame carries a positive mask: {image}")
            allowed[f"{seq}/{frame}"] = {"path": image, "group": group, "sequence": seq,
                                         "label_code": 1, "label_path": member, "boxes": []}
    return allowed, sorted(reserved)


def fabrid_quarantine(fabrid_zip, publisher):
    rows = read_jsonl(fabrid_zip.read("fabrid/manifest.jsonl"))
    source_yaml, = [n for n in publisher.namelist() if n.endswith("annotation dataset)/data.yaml")]
    names = yaml.safe_load(publisher.read(source_yaml))["names"]
    mapped = {idx: FABRID_MAP[name] for idx,name in enumerate(names)}
    prefix = source_yaml.removesuffix("data.yaml")
    out = {}
    for r in rows:
        if r["output"] is not None or r["split"] != "train":
            continue
        path = r["source_image"]
        raw_label = str(PurePosixPath(path.replace("/images/","/labels/")).with_suffix(".txt"))
        label = publisher.read(prefix + raw_label)
        if sha(label) != r["source_label_sha256"]:
            raise ValueError(f"Quarantine label changed: {path}")
        out[PurePosixPath(path).stem] = {**r, "path": prefix+path, "label_path": prefix+raw_label,
            "boxes": [(cat, box(p).tolist()) for cat,p in zip_label(label,mapped,polygons=True)]}
    return out


def inventory_v1(v1, factory):
    statistics = json.loads(v1.read("statistics.json"))
    admissions = {Path(r["source_path"]).stem.casefold() for r in read_jsonl(v1.read("manifest.jsonl"))
                  if r["source"] == "Fabric Anomaly Recognition"}
    duplicates = {r["key"] for r in statistics["factory"]["review_duplicate_exclusions"]}
    counts = defaultdict(Counter)
    ledger = []
    for row in factory["rows"]:
        key = row["key"]
        kind = row["category_folder"]
        expected = {"Broken End":3,"Hole":1,"oil":2}[kind]
        if key in admissions:
            reason = "admitted"
        elif not row["label"]:
            reason = "missing paired label"
        elif key in duplicates:
            reason = "confirmed duplicate in reviewed shortlist"
        elif {cls for cls,_ in row["boxes"]} != {expected}:
            reason = "mixed source classes, not admitted"
        else:
            reason = "paired, no recorded per-image exclusion verdict"
        counts[kind][reason] += 1
        ledger.append({"key":key,"folder":kind,"reason":reason})
    if sum(sum(x.values()) for x in counts.values()) != 2157 or len(admissions) != 28:
        raise ValueError("Factory inventory differs from V1")
    return {"counts":counts, "orphan_labels":factory["orphan_labels"], "images":ledger}


def candidate_inventory(archives):
    factory = json.loads((RUNTIME / "combined-v1/factory-inventory.json").read_bytes())
    bdfd, filters, reserved_bdfd = bdfd_candidates(archives["bdfd"])
    ts, reserved = ts_candidates(archives["ts"])
    fabrid = fabrid_quarantine(archives["base"],archives["publisher"])
    candidates = {"bdfd": bdfd, "ts": ts, "fabrid": fabrid,
                  "factory": {r["key"]: r for r in factory["rows"]},
                  "bdfd_filters": filters, "ts_reserved_groups": reserved}
    return candidates, reserved_bdfd, factory


def prepare(archives, output):
    candidates, _, factory = candidate_inventory(archives)
    dump(output / "v1-factory-exclusions.json", inventory_v1(archives["v1"], factory))
    dump(output / "review-candidates.json", candidates)


def reviewed_additions(archives, candidates, review):
    groups = set()
    originals = set()
    for key, reason in sorted(review["bdfd"].items()):
        row = candidates["bdfd"][key]
        native = row["classes"]
        if native not in BDFD_MAP or not reason.strip():
            raise ValueError(f"Missing reviewed BDFD9 defect evidence: {key}")
        group = row["group_id"]
        identity = original_identity(row)
        if not group or group in groups or identity in originals:
            raise ValueError(f"Repeated BDFD9 capture group or original: {key}")
        groups.add(group)
        originals.add(identity)
        image = archives["bdfd"].read(row["path"])
        source_label = archives["bdfd"].read(row["label_path"])
        native_id, target = BDFD_MAP[native]
        label = label_bytes(zip_label(source_label, {native_id: target}))
        capture = {field: row[field] for field in (
            "factory_id", "device", "capture_date", "capture_datetime", "fabric_type",
            "fabric_detail", "original_filename")}
        yield make_addition("BDFD9 v3", f"bdfd9-{key.lower()}", group, row, image, label,
                            reason, native_class=native, capture=capture,
                            acquisition_cohort=row["factory_id"],
                            source_label_sha256=sha(source_label),
                            expected_size=(int(row["width"]), int(row["height"])))

    groups.clear()
    for key in sorted(review["ts"]):
        row = candidates["ts"][key]
        group = row["group"]
        if group in groups:
            raise ValueError(f"Repeated TSFabrics sequence group: {key}")
        groups.add(group)
        metadata = archives["ts"].read(row["label_path"])
        yield make_addition(
            "TSFabrics", "tsfabrics-" + key.replace("/", "-") + ".jpeg", group, row,
            archives["ts"].read(row["path"]), b"", "Publisher CSV label 1 (normal without cutline).",
            sequence=row["sequence"], native_class="Normal without cutline", label_code=row["label_code"],
            acquisition_cohort=group.split("_")[0], source_label_sha256=sha(metadata))

    for key, decision in sorted(review["factory"].items()):
        row = candidates["factory"][key]
        category = decision["class"]
        image = archives["factory"].read(row["image"])
        if category != {"Hole": 1, "oil": 2}[row["category_folder"]] or sha(image) != row["image_sha256"]:
            raise ValueError(f"Manual review source or class changed: {key}")
        w, h = row["size"]
        annotations = []
        for x1, y1, x2, y2 in decision["boxes_xyxy_px"]:
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                raise ValueError(f"Manual coordinates outside source frame: {key}")
            annotations.append((category, np.array([[x1/w, y1/h], [x2/w, y2/h]])))
        if not annotations or not decision["reason"].strip():
            raise ValueError(f"Missing manual annotation evidence: {key}")
        slug = re.sub(r"[^a-z0-9]+", "-", key).strip("-")
        yield make_addition(
            "Fabric Anomaly Recognition", f"factory-v2-{slug}.jpg", "factory-unverified-capture",
            {"path": row["image"], "label_path": row["label"]}, image, label_bytes(annotations),
            decision["reason"], expected_size=(w, h), native_class=row["category_folder"],
            annotation="manual_box", reviewed_boxes_xyxy_px=decision["boxes_xyxy_px"])


def make_addition(source, filename, group, row, image, label, reason, expected_size=None, **metadata):
    with Image.open(io.BytesIO(image)) as photo:
        size = photo.size
        if photo.getexif().get(274, 1) != 1 or (expected_size and size != expected_size):
            raise ValueError(f"Source image orientation or dimensions changed: {row['path']}")
    record = describe_record({
        "output": f"train/images/{filename}", "split": "train", "source": source,
        "source_path": row["path"], "source_label_path": row["label_path"],
        "group": group, "review": reason, **metadata,
    }, image, label)
    if (record["width"], record["height"]) != size:
        raise ValueError(f"Decoded image geometry differs: {row['path']}")
    return record, image, label


class DuplicateIndex:
    def __init__(self):
        self.names = []
        self.hashes = []
        self.views = []
        self.pixels = {}

    def add(self, name, fingerprint):
        pixels, hashes, views = fingerprint
        self.pixels.setdefault(pixels, name)
        self.names.append(name)
        self.hashes.append(hashes[0])
        self.views.append(views[0])

    def compare(self, fingerprint, *, hamming, mean_distance):
        exact = self.pixels.get(fingerprint[0])
        if exact is not None:
            return {"reference": exact, "method": "exact decoded pixels"}
        if self.names:
            match = next(matches(fingerprint, np.asarray(self.hashes), np.asarray(self.views),
                                 hamming=hamming, mean_distance=mean_distance), None)
            if match:
                index, _, distance = match
                return {"reference": self.names[index], "method": "D4 pHash and RGB MAE",
                        "rgb_mae": distance}
        return None


def screen_additions(v1, archives, inherited, additions, reserved_bdfd):
    references = {key: DuplicateIndex() for key in ("v1", "bdfd", "ts", "additions")}
    for row in inherited:
        member = row["output"]
        references["v1"].add(member, signature(v1.read(member)))
    for row in reserved_bdfd:
        member = f'BDFD9_v3/{row["split"]}/images/{row["filename"]}'
        references["bdfd"].add(member, signature(archives["bdfd"].read(member)))
    for row in read_jsonl(TS_MANIFEST.read_bytes()):
        if row["output"].startswith("train/"):
            continue
        frame = PurePosixPath(row["output"]).stem.removeprefix(row["sequence"] + "-")
        member = f'TSfabrics/IMAGE/{row["sequence"]}/{frame}.jpeg'
        image = archives["ts"].read(member)
        if sha(image) != row["source_sha256"]:
            raise ValueError(f"TSFabrics benchmark source hash differs: {member}")
        references["ts"].add(member, signature(image))

    accepted, excluded = [], []
    for record, image, label in additions:
        fp = signature(image)
        source = record["source"]
        keys = ["v1", "additions"]
        if source == "BDFD9 v3":
            keys.append("bdfd")
        if source == "TSFabrics":
            keys.append("ts")
        for key in keys:
            hamming, distance = (10, 10) if key == "additions" else (8, 7)
            match = references[key].compare(fp, hamming=hamming, mean_distance=distance)
            if match:
                excluded.append({"source": source, "image": record["source_path"], "reference_set": key, **match})
                break
        else:
            accepted.append((record, image, label))
            references["additions"].add(record["source_path"], fp)
    return accepted, {"references": {key: len(value.names) for key, value in references.items()},
                      "exclusions": excluded}


def counts(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["source"]].append(row)

    def summarize(items):
        categories = (*NAMES, "Clean")
        images = dict.fromkeys(categories, 0)
        boxes = dict.fromkeys(NAMES, 0)
        groups = set()
        class_groups = {name: set() for name in categories}
        cohorts = defaultdict(set)
        for row in items:
            group = (row["source"], row["group"])
            if row["group"] != "factory-unverified-capture":
                groups.add(group)
            for cls in row["classes"]:
                boxes[NAMES[cls]] += 1
            for name in ({NAMES[cls] for cls in row["classes"]} or {"Clean"}):
                images[name] += 1
                if group in groups:
                    class_groups[name].add(group)
                if row.get("acquisition_cohort"):
                    cohorts[name].add(row["acquisition_cohort"])
        return {"images": len(items), "clean": images["Clean"], "images_by_class": images,
                "boxes_by_class": boxes, "identified_capture_groups": len(groups),
                "groups_by_class": {name: len(values) for name, values in class_groups.items()},
                "images_without_capture_id": sum(r["group"] == "factory-unverified-capture" for r in items),
                "acquisition_cohorts_by_class": {name: sorted(values) for name, values in cohorts.items()}}

    return {"total": summarize(rows), "sources": {source: summarize(items) for source, items in grouped.items()}}


def verify(path, v1_path, base_path):
    # V1 verification also checks the original FabriD benchmark bytes and baseline subset.
    verify_combined(path, base_path)
    with ZipFile(path) as v2, ZipFile(v1_path) as v1:
        failed = v2.testzip()
        if failed:
            raise ValueError(f"ZIP CRC failed: {failed}")
        manifest = v2.read("manifest.jsonl")
        inherited_manifest = v1.read("manifest.jsonl")
        if not manifest.startswith(inherited_manifest):
            raise ValueError("An inherited manifest row was edited or removed")
        inherited = read_jsonl(inherited_manifest)
        rows = read_jsonl(manifest)
        additions = rows[len(inherited):]
        members = [row[key] for row in rows for key in ("output", "label")]
        if len(members) != len(set(members)):
            raise ValueError("Manifest contains duplicate outputs")
        metadata = {"data.yaml", "weights/yolov8s.pt", "manifest.jsonl", "statistics.json", "SOURCES.md"}
        if set(v2.namelist()) != set(members) | metadata:
            raise ValueError("Unexpected manifest or archive membership")
        if any(row["split"] != "train" or not row["output"].startswith("train/images/")
               or not row["label"].startswith("train/labels/") for row in additions):
            raise ValueError("V2 addition outside training")
        for name in set(v1.namelist()) - {"manifest.jsonl", "statistics.json", "SOURCES.md"}:
            if v2.read(name) != v1.read(name):
                raise ValueError(f"Combined V1 member changed: {name}")
        for row in additions:
            label = v2.read(row["label"])
            if label != label_bytes(zip_label(label, {cls: cls for cls in range(len(NAMES))})):
                raise ValueError(f"Noncanonical detection label: {row['label']}")
            with Image.open(io.BytesIO(v2.read(row["output"]))) as image:
                image.load()
                if image.size != (row["width"], row["height"]):
                    raise ValueError(f"Decoded dimensions differ: {row['output']}")
        stats = json.loads(v2.read("statistics.json"))
        split_counts = {split: counts([r for r in rows if r["split"] == split])
                        for split in ("train", "valid", "test", "baseline_train")}
        if (stats["manifest_sha256"] != sha(manifest) or stats["splits"] != split_counts
                or not additions or stats["additions"] != counts(additions)):
            raise ValueError("Archive statistics differ from verified contents")
    return stats


def build(archives, paths, output, review_payload):
    target = output / ARCHIVE_NAME
    if target.exists():
        raise FileExistsError(f"Existing archive is {target}. Use a new --output directory.")
    print("Checking source archives and reviewed candidates", flush=True)
    v1 = archives["v1"]
    source_hashes = {name: file_sha(paths[name]) for name in ("bdfd", "ts", "factory")}
    if source_hashes["bdfd"] != BDFD_SHA:
        raise ValueError("BDFD9 archive failed the pinned SHA-256")
    with paths["ts"].open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != TS_MD5:
            raise ValueError("TSFabrics archive failed the publisher MD5")
    if source_hashes["factory"] != json.loads(v1.read("statistics.json"))["source_sha256"]["factory"]:
        raise ValueError("Factory archive differs from V1")
    candidates, reserved_bdfd, _ = candidate_inventory(archives)
    review = json.loads(review_payload)
    if review["fabrid_quarantine"]["reinstated"] != 0:
        raise ValueError("FabriD quarantine reinstatement requires an explicit implementation")
    inherited_manifest = v1.read("manifest.jsonl")
    inherited = read_jsonl(inherited_manifest)
    proposed = list(reviewed_additions(archives, candidates, review))
    print(f"Screening {len(proposed)} reviewed images against existing and reserved captures", flush=True)
    additions, screen = screen_additions(v1, archives, inherited, proposed, reserved_bdfd)
    if not {"BDFD9 v3", "TSFabrics"} <= {record["source"] for record, _, _ in additions}:
        raise ValueError(f"Both new sources must contribute verified additions: {screen}")
    rows = inherited + [record for record, _, _ in additions]
    manifest = inherited_manifest + "".join(json.dumps(record, ensure_ascii=False) + "\n"
                                           for record, _, _ in additions).encode("utf-8")
    stats = {
        "dataset": "FiberVision Combined V2", "parent_archive_sha256": V1_SHA,
        "manifest_sha256": sha(manifest), "weights_sha256": WEIGHTS_SHA,
        "source_sha256": source_hashes, "review_sha256": sha(review_payload),
        "splits": {split: counts([r for r in rows if r["split"] == split])
                   for split in ("train", "valid", "test", "baseline_train")},
        "additions": counts([r for r, _, _ in additions]),
        "reviewed_candidates": len(proposed), "duplicate_screen": screen,
        "bdfd_filters": candidates["bdfd_filters"], "ts_reserved_groups": candidates["ts_reserved_groups"],
        "fabrid_quarantine": review["fabrid_quarantine"],
        "group_scope": {
            "FabriD V5": "V1 inferred capture groups",
            "BDFD9 v3": "Publisher near-duplicate/burst IDs; each factory is a single acquisition session",
            "TSFabrics": "Separate sequence conditions across three fabric types (T1, T2, T3)",
            "Fabric Anomaly Recognition": "Physical capture identities unavailable",
        },
    }
    with TemporaryDirectory(dir=output, prefix="combined-v2-build-") as temporary:
        pending = Path(temporary) / ARCHIVE_NAME
        with ZipFile(pending, "w") as out:
            def store(name, payload, compression=ZIP_DEFLATED):
                out.writestr(ZipInfo(name), payload, compress_type=compression)

            for member in v1.infolist():
                if member.filename not in {"manifest.jsonl", "statistics.json", "SOURCES.md"}:
                    store(member.filename, v1.read(member), member.compress_type)
            for row, image, label in additions:
                store(row["output"], image, ZIP_STORED)
                store(row["label"], label)
            store("SOURCES.md", v1.read("SOURCES.md") + b"\n" + SOURCES.encode())
            store("manifest.jsonl", manifest)
            store("statistics.json", json.dumps(stats, indent=2).encode("utf-8"))
        print("Verifying ZIP contents, manifest, YOLO labels, and frozen benchmarks", flush=True)
        verify(pending, paths["v1"], paths["base"])
        digest = file_sha(pending)
        target.hardlink_to(pending)
    (output / "data.yaml").write_bytes(v1.read("data.yaml"))
    dump(output / "statistics.json", stats)
    (output / (ARCHIVE_NAME + ".sha256")).write_text(f"{digest}  {ARCHIVE_NAME}\n", encoding="ascii")
    print(f"Verified {target}: {len(rows)} images including {len(additions)} new training images\nSHA-256 {digest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "build", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--review", type=Path, default=REVIEW)
    args = parser.parse_args()
    fabrid = archive_paths(Path("D:/FiberVision_Datasets"))
    paths = {**fabrid, "bdfd": BDFD_PATH, "ts": TS_PATH,
             "v1": RUNTIME / "combined-v1/fibervision-combined-v1.zip"}
    if file_sha(paths["v1"]) != V1_SHA:
        raise ValueError("Expected the verified Combined V1 archive")
    if args.stage == "verify":
        target = args.output / ARCHIVE_NAME
        expected = (args.output / (ARCHIVE_NAME + ".sha256")).read_text(encoding="ascii").split()[0]
        if file_sha(target) != expected:
            raise ValueError("Final ZIP SHA-256 differs from its checksum")
        verify(target, paths["v1"], paths["base"])
        print(f"Verified {target} (SHA-256 {expected})")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        archives = {key: stack.enter_context(ZipFile(path)) for key, path in paths.items()}
        if args.stage == "prepare":
            prepare(archives, args.output)
        else:
            build(archives, paths, args.output, args.review.read_bytes())


if __name__ == "__main__":
    main()
