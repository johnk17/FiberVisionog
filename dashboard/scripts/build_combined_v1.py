"""Build FiberVision Combined V1 from local publisher archives and an explicit image review."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import re
import threading
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[2]
NAMES = ("Needle Mark", "Hole", "Stain", "Missing Yarn")
MAPPING = {0: 1, 1: 3, 2: 2}
FABRID_MAP = {"Needle Mark Defect": 0, "hole Defect": 1, "stain Defect": 2, "missing yarn Defect": 3}
BASE_SHA = "9ad777e209d893521384d53521803f42b93a334c52e3df2c0d7443c6378fdaee"
WEIGHTS_SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
REMOVALS = {
    "4135c1a63a48abd5eee92655": 8,  # frame-sized box, seven individual marks retained
    "362804099cfdd5f3f7e24798": 2,
    "4a08d877a7c78d2ab6a24632": 2,
    "cbd2699d9eae2b15d7e28f0e": 1,  # the second contour covers the same blotch more fully
    "e180d969e36bc173e7bd74b4": 2,
}
CHAIN_REVIEWED = {"76485ea145c32003bf15bfcd", "f3e81e110659ad7ec1450b2c", "79fc75c4b0c1b3240cd98ab6"}
IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
SOURCES = """# FiberVision Combined V1 sources

FabriD V5 by Sabbir Ahmed and coauthors, DOI 10.17632/vncdwps24r.5, CC BY 4.0.
https://data.mendeley.com/datasets/vncdwps24r/5

Fabric Anomaly Recognition Dataset by Md Amir Hamza and coauthors, DOI 10.17632/h2ytgy2pmb.1, CC BY 4.0.
https://data.mendeley.com/datasets/h2ytgy2pmb/1

Changes include training-frame registration, conversion of polygons to YOLO boxes, five label repairs,
factory example selection and class remapping. The FabriD benchmark images and labels are preserved.
License: https://creativecommons.org/licenses/by/4.0/
"""
cv2.setNumThreads(1)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def zip_label(content, mapping, polygons=False):
    result = []
    for line in content.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        category, *coords = line.split()
        cls = mapping[int(category)]
        points = np.array(coords, dtype=float)
        if not np.isfinite(points).all():
            raise ValueError("Nonfinite annotation")
        if len(points) == 4:
            x, y, w, h = points
            points = np.array([[x-w/2, y-h/2], [x+w/2, y-h/2], [x+w/2, y+h/2], [x-w/2, y+h/2]])
        elif polygons and len(points) >= 6 and len(points) % 2 == 0:
            points = points.reshape(-1, 2)
        else:
            raise ValueError("Invalid annotation layout")
        if points.min() < -0.001 or points.max() > 1.001 or np.ptp(points, axis=0).min() <= 0:
            raise ValueError("Annotation outside frame or without positive size")
        result.append((cls, points.clip(0, 1)))
    return result


def box(points):
    return np.r_[points.min(axis=0), points.max(axis=0)]


def label_bytes(annotations):
    lines = []
    for cls, polygon in annotations:
        x1, y1, x2, y2 = box(polygon)
        values = ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)
        lines.append(f"{cls} " + " ".join(f"{value:.10f}" for value in values) + "\n")
    return "".join(lines).encode()


def archive_paths(root):
    """Find by archive content. Identical alternate copies are allowed."""
    found = defaultdict(list)
    for path in sorted(root.rglob("*.zip"), key=lambda item: (len(item.parts), str(item))):
        with ZipFile(path) as archive:
            names = archive.namelist()
            if "fabrid/manifest.jsonl" in names and "weights/yolov8s.pt" in names:
                found["base"].append(path)
            elif any("/Broken End/" in name for name in names) and any("/labels/labels/" in name for name in names):
                found["factory"].append(path)
            elif any("Original Data)/" in name for name in names) and any("annotation dataset)/data.yaml" in name for name in names):
                found["publisher"].append(path)
    paths = {}
    for kind in ("base", "publisher", "factory"):
        if not found[kind]:
            raise FileNotFoundError(f"Missing {kind} archive under {root}")
        paths[kind] = found[kind][0]
        if len(found[kind]) > 1:
            hashes = {file_sha(path) for path in found[kind]}
            if len(hashes) != 1:
                raise ValueError(f"Multiple different {kind} archives found: {found[kind]}")
    return paths


def cv_decode(payload):
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image decode failed")
    return image


def thumb(image, size):
    h, w = image.shape[:2]
    return cv2.resize(image, (round(size*w/max(h,w)), round(size*h/max(h,w))), interpolation=cv2.INTER_AREA)


def archive_photo(archive, member):
    payload = archive.read(member)
    with Image.open(io.BytesIO(payload)) as image:
        info = image.getexif()
        orientation = info.get(274, 1)
        exif = info.get_ifd(34665)
        date = str(exif.get(36867) or info.get(306) or "")
        camera = " ".join(str(info.get(tag, "")).strip() for tag in (271, 272)).strip()
        w, h = image.size
    return payload, date, camera, orientation, (w, h)


def inspect_factory(path, output):
    """Inventory exact image/label pairs and preserve EXIF evidence for split planning."""
    with ZipFile(path) as archive:
        images, labels = {}, {}
        for name in archive.namelist():
            member = PurePosixPath(name)
            target = images if member.suffix.lower() in IMAGE_TYPES else labels if member.suffix.lower() == ".txt" else None
            if target is not None:
                if member.stem.casefold() in target:
                    raise ValueError(f"Ambiguous factory member {name}")
                target[member.stem.casefold()] = name
        rows = []
        for index, (key, name) in enumerate(sorted(images.items())):
            payload, date, camera, orientation, size = archive_photo(archive, name)
            label = labels.get(key)
            row = {"key": key, "image": name, "label": label, "size": size, "orientation": orientation,
                   "date": date, "camera": camera, "image_sha256": sha(payload),
                   "category_folder": PurePosixPath(name).parent.name}
            try:
                row["boxes"] = [(cls, box(points).tolist()) for cls, points in zip_label(archive.read(label), MAPPING)] if label else []
                row["status"] = "paired" if row["boxes"] else "missing_or_empty"
                if orientation != 1:
                    row["status"] = "noncanonical_orientation"
            except (KeyError, ValueError) as error:
                row.update(status="invalid", error=str(error), boxes=[])
            rows.append(row)
            if index % 500 == 0:
                print(f"Factory archive inspected {index}/{len(images)}", flush=True)
        dump(output / "factory-inventory.json", {"image_count": len(images), "label_count": len(labels),
             "orphan_labels": sorted(labels[k] for k in labels.keys()-images.keys()), "rows": rows})


REGISTRATION = threading.local()


def registration(exported, original):
    """Fit a near-full-frame affine registration using spatially distributed SIFT inliers."""
    if not hasattr(REGISTRATION, "sift"):
        REGISTRATION.sift = cv2.SIFT_create(nfeatures=1250)
    source = cv2.cvtColor(exported, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(thumb(original, 640), cv2.COLOR_BGR2GRAY)
    a, ad = REGISTRATION.sift.detectAndCompute(source, None)
    b, bd = REGISTRATION.sift.detectAndCompute(target, None)
    if ad is None or bd is None or min(len(ad), len(bd)) < 2:
        return None
    matcher = cv2.BFMatcher()
    matches = []
    for pair in matcher.knnMatch(ad, bd, k=2):
        if len(pair) == 2 and pair[0].distance < .72*pair[1].distance:
            matches.append(pair[0])
    if len(matches) < 25:
        return None
    points = np.float32([a[m.queryIdx].pt for m in matches])
    targets = np.float32([b[m.trainIdx].pt for m in matches])
    matrix, flags = cv2.estimateAffinePartial2D(points, targets, method=cv2.RANSAC, ransacReprojThreshold=1.6)
    if matrix is None:
        return None
    keep = flags[:, 0].astype(bool)
    h, w = source.shape
    residual = np.linalg.norm(cv2.transform(points[None, keep], matrix)[0] - targets[keep], axis=1)
    if (keep.sum() < 25 or keep.mean() < .63 or np.ptp(points[keep], axis=0).min() < 0.37*min(h, w)
            or np.median(residual) > .6 or np.percentile(residual, 90) > 1.35):
        return None
    oh, ow = original.shape[:2]
    matrix[0] *= ow / target.shape[1]
    matrix[1] *= oh / target.shape[0]
    archive_corners = np.float32([[[0, 0], [w, 0], [w, h], [0, h]]])
    mapped = cv2.transform(archive_corners, matrix)[0]
    native_boundary = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
    mapped_area = cv2.contourArea(mapped)
    if mapped_area <= .98*ow*oh:
        return None
    overlap, _ = cv2.intersectConvexConvex(native_boundary, mapped)
    if min(overlap/(ow*oh), overlap/mapped_area) < .985:
        return None
    return matrix, {"inliers": int(keep.sum()), "inlier_fraction": round(float(keep.mean()), 4),
                    "median_px": round(float(np.median(residual)), 4),
                    "p90_px": round(float(np.percentile(residual, 90)), 4)}


def rebuild_fabrid(paths, output):
    """Restore verified native training pixels while retaining the canonical benchmark bytes."""
    if file_sha(paths["base"]) != BASE_SHA:
        raise ValueError("Unexpected packaged FabriD SHA-256")
    staged = output / "fabrid-stage.zip"
    pending = staged.with_suffix(".partial")
    with ZipFile(paths["base"]) as base, ZipFile(paths["publisher"]) as publisher:
        source_yaml, = [name for name in publisher.namelist() if name.endswith("annotation dataset)/data.yaml")]
        native_root, = {name.split("Original Data)/", 1)[0] + "Original Data)/"
                        for name in publisher.namelist() if "Original Data)/" in name}
        source_root = source_yaml.removesuffix("data.yaml")
        source_ids = {i: FABRID_MAP[name] for i, name in enumerate(yaml.safe_load(publisher.read(source_yaml))["names"])}
        raw_rows = [r for line in base.read("fabrid/manifest.jsonl").splitlines()
                    if (r := json.loads(line))["output"]]
        protected_original_names = {name for r in raw_rows if r["split"] != "train" for name in r["original_images"]}

        def reconstruct(r):
            image_path = r["output"]
            label_path = str(PurePosixPath(image_path.replace("/images/", "/labels/")).with_suffix(".txt"))
            data = base.read("fabrid/" + image_path)
            label = base.read("fabrid/" + label_path)
            if sha(data) != r["image_sha256"] or sha(label) != r["label_sha256"]:
                raise ValueError(f"Base row was changed: {image_path}")
            ident = PurePosixPath(image_path).stem
            removal = REMOVALS.get(ident)
            selected = None
            annotations = zip_label(label, {i: i for i in range(len(NAMES))})
            if r["split"] == "train":
                raw_path = PurePosixPath(r["source_image"].replace("/images/", "/labels/")).with_suffix(".txt")
                raw_label = publisher.read(source_root + raw_path.as_posix())
                if sha(raw_label) != r["source_label_sha256"]:
                    raise ValueError(f"Publisher label mismatch: {raw_path}")
                source = zip_label(raw_label, source_ids, polygons=True)
                mapped = []
                for cls, points in annotations:
                    matching = [p for c, p in source if c == cls and np.max(np.abs(box(points)-box(p))) < 2e-6]
                    if not matching:
                        raise ValueError(f"Archived box cannot be traced to a publisher polygon: {image_path}")
                    mapped.append((cls, matching[0]))
                if removal:
                    del mapped[removal-1]
                    label = b"".join(line for i,line in enumerate(label.splitlines(keepends=True),1) if i != removal)
                    annotations = zip_label(label, {i:i for i in range(4)})
                    if not annotations:
                        raise ValueError(f"Positive image lost its labels: {image_path}")
                if r["original_images"]:
                    exported = cv_decode(data)
                    h,w = exported.shape[:2]
                    for name in r["original_images"]:
                        if name in protected_original_names:
                            continue
                        photo, _, _, orientation, (ow,oh) = archive_photo(publisher, native_root+name)
                        if orientation != 1 or ow*oh <= w*h or (selected and ow*oh < math.prod(selected["size"])):
                            continue
                        original = cv_decode(photo)
                        transform = registration(exported, original)
                        if transform is None:
                            continue
                        matrix, evidence = transform
                        native_labels = [(c, cv2.transform((points*(w,h))[None],matrix)[0] / (ow,oh))
                                         for c, points in mapped]
                        if any(p.min() < -.0015 or p.max() > 1.0015 for _,p in native_labels):
                            continue
                        native_label = label_bytes([(c,p.clip(0,1)) for c,p in native_labels])
                        if selected is None or (ow*oh,evidence["inliers"]) > (math.prod(selected["size"]),selected["inliers"]):
                            selected = {"member":name, "size":[ow,oh], **evidence, "transform": matrix.tolist()}
                            result = photo, native_label
            record = {"output":image_path, "split":r["split"], "source":"FabriD V5",
                      "source_path":r["source_image"], "group":r["capture_group"], "removal_line":removal,
                      "needle_chain_reviewed":ident in CHAIN_REVIEWED, "native":selected}
            return record, (data,label), result if selected else None

        inventory, used = [], set()
        with ZipFile(pending, "w") as out, ThreadPoolExecutor(max_workers=6) as threads:
            for i, (record, fallback, restored) in enumerate(threads.map(reconstruct,raw_rows)):
                if restored is not None and record["native"]["member"] not in used:
                    data,label = restored
                    used.add(record["native"]["member"])
                else:
                    data,label = fallback
                    if record["native"] is not None:
                        record["native"] = None
                        record["fallback"] = "publisher file already used by an earlier training image"
                image_path = record["output"]
                label_path = str(PurePosixPath(image_path.replace("/images/","/labels/")).with_suffix(".txt"))
                out.writestr(image_path,data,compress_type=ZIP_STORED)
                out.writestr(label_path,label,compress_type=ZIP_DEFLATED)
                inventory.append(record)
                if i % 250 == 0:
                    print(f"FabriD reconstructed {i}/{len(raw_rows)} (native {len(used)})",flush=True)
            weights = base.read("weights/yolov8s.pt")
            if sha(weights) != WEIGHTS_SHA:
                raise ValueError("Unexpected official YOLOv8s checkpoint")
            out.writestr("weights/yolov8s.pt",weights)
            out.writestr("fabrid-stage.json", json.dumps(inventory), compress_type=ZIP_DEFLATED)
    pending.replace(staged)
    print(f"FabriD stage complete, restored {len(used)} native originals", flush=True)


def signature(payload):
    image = cv_decode(payload)
    pixels = sha(str(image.shape).encode() + image.tobytes())
    color = cv2.resize(image, (32,32), interpolation=cv2.INTER_AREA)
    views = [np.rot90(color,k) for k in range(4)] + [np.fliplr(np.rot90(color,k)) for k in range(4)]
    hashes = []
    for view in views:
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        coeff = cv2.dct(gray.astype(np.float32))[:8,:8].ravel()[1:]
        bits = (coeff > np.median(coeff)).astype(np.uint8)
        hashes.append(int.from_bytes(np.packbits(bits).tobytes(),"big"))
    return pixels, np.asarray(hashes,dtype=np.uint64), np.asarray(views,dtype=np.uint8)


def matches(query, reference_hashes, reference_views, *, hamming=8, mean_distance=7.0):
    _, hashes, views = query
    for variant, (key, view) in enumerate(zip(hashes,views,strict=True)):
        indices = np.flatnonzero(np.bitwise_count(reference_hashes ^ key) <= hamming)
        if not len(indices):
            continue
        diffs = np.mean(np.abs(reference_views[indices].astype(np.int16) - view),axis=(1,2,3))
        for index, diff in zip(indices,diffs,strict=True):
            if diff <= mean_distance:
                yield int(index), variant, round(float(diff),4)


def describe_record(item, image, label):
    path = PurePosixPath(item["output"])
    annotations = zip_label(label, {i:i for i in range(4)})
    height,width = cv_decode(image).shape[:2]
    return {**item, "width":width, "height":height, "image_sha256":sha(image), "label_sha256":sha(label),
            "label":str(PurePosixPath(str(path).replace("/images/","/labels/")).with_suffix(".txt")),
            "classes":[cls for cls,_ in annotations], "clean":not annotations}


def baseline_subset(records, count=160):
    """Sample all capture groups before taking a second image from a group."""
    shelves = defaultdict(list)
    for record in records:
        if record["split"] == "train":
            shelves[record["group"]].append(record)
    for shelf in shelves.values():
        shelf.sort(key=lambda item: sha(("42:"+item["output"]).encode()))
    return list(itertools.islice(
        (record for level in itertools.zip_longest(*shelves.values()) for record in level if record),count))


def build_combined(paths, output, review):
    factory_inventory = json.loads((output/"factory-inventory.json").read_bytes())
    candidates = {r["key"]:r for r in factory_inventory["rows"]}
    required = set(review)
    if not required or not required <= candidates.keys() or any(candidates[k]["status"] != "paired" for k in required):
        raise ValueError("Factory review must name paired, valid images present in this archive")
    staged = output/"fabrid-stage.zip"
    target = output/"fibervision-combined-v1.zip"
    if target.exists():
        raise FileExistsError(f"Use an unused final output path. Existing archive is {target}")
    pending = target.with_suffix(".partial")
    with ZipFile(staged) as base, ZipFile(paths["base"]) as original, ZipFile(paths["factory"]) as supplement:
        roots = json.loads(base.read("fabrid-stage.json"))
        by_index = sorted(roots,key=lambda r:(r["split"]=="train",r["split"],r["output"]))
        stats, train_exclusions = {}, []
        native_fallback = []
        manifest = []
        with ZipFile(pending,"w") as out:
            base_keys, digest_lookup = [], {}
            ref_hash = np.zeros(len(by_index), dtype=np.uint64)
            ref_view = np.zeros((len(by_index),32,32,3),dtype=np.uint8)

            def conflict_with(index, split, fp, keys=base_keys):
                exact = digest_lookup.get(fp[0])
                if exact is not None and keys[exact]["split"] != split:
                    return keys[exact]["output"], "exact decoded pixel hash"
                for matched, _, diff in matches(fp,ref_hash[:index],ref_view[:index]):
                    if keys[matched]["split"] != split:
                        return keys[matched]["output"], f"rotated/mirrored pHash + RGB MAE {diff}"
                return None

            def store(item, data, label):
                rec = describe_record(item,data,label)
                out.writestr(rec["output"],data,compress_type=ZIP_STORED)
                out.writestr(rec["label"],label,compress_type=ZIP_DEFLATED)
                manifest.append(rec)

            for i,item in enumerate(by_index):
                name,split = item["output"],item["split"]
                label_name = str(PurePosixPath(name.replace("/images/","/labels/")).with_suffix(".txt"))
                data,label = base.read(name),base.read(label_name)
                fp = signature(data)
                conflict = conflict_with(len(base_keys), split, fp)
                if conflict and split != "train":
                    raise ValueError(f"Fixed FabriD benchmarks contain a duplicate candidate {name}, {conflict}")
                if conflict and item["native"]:
                    native_fallback.append({"output":name,"duplicate":conflict})
                    data = original.read("fabrid/"+name)
                    ref_label = original.read("fabrid/"+label_name)
                    removed = item["removal_line"]
                    label = b"".join(line for j,line in enumerate(ref_label.splitlines(keepends=True),1) if j != removed)
                    item = {**item, "native":None, "fallback":"native image screened against benchmark"}
                    fp = signature(data)
                    conflict = conflict_with(len(base_keys),split,fp)
                if conflict:
                    train_exclusions.append({"output":name,"duplicate":conflict})
                    continue
                pos = len(base_keys)
                ref_hash[pos],ref_view[pos] = fp[1][0],fp[2][0]
                digest_lookup.setdefault(fp[0],pos)
                base_keys.append(item)
                store(item,data,label)
                if i % 500 == 0:
                    print(f"Combined split verification {i}/{len(by_index)}",flush=True)

            factory_train, factory_hold = [], []
            factory_hashes, factory_views, factory_pixels = [], [], {}
            factory_duplicate_screen = []
            for i,row in enumerate(factory_inventory["rows"]):
                name = row["key"]
                data = supplement.read(row["image"])
                if sha(data) != row["image_sha256"]:
                    raise ValueError(f"Factory inventory bytes differ at {name}")
                fp = signature(data)
                exact = digest_lookup.get(fp[0])
                other = (base_keys[exact]["output"], "exact decoded pixel hash") if exact is not None else None
                if other is None:
                    match = next(matches(fp,ref_hash[:len(base_keys)],ref_view[:len(base_keys)]), None)
                    if match:
                        other = (base_keys[match[0]]["output"],f"rotated/mirrored pHash + RGB MAE {match[2]}")
                if other:
                    factory_duplicate_screen.append({"key":name,"matches":other})
                if name not in required:
                    continue
                prior = factory_pixels.get(fp[0])
                if other is None and prior is not None:
                    other = (prior,"exact decoded pixel hash")
                if other is None and factory_hashes:
                    match = next(matches(fp,np.asarray(factory_hashes),np.asarray(factory_views),hamming=10,mean_distance=10), None)
                    if match:
                        other = (factory_train[match[0]]["key"],f"rotated/mirrored pHash + RGB MAE {match[2]}")
                if other:
                    factory_hold.append({"key":name,"matches":other})
                    continue
                annotations = zip_label(supplement.read(row["label"]),MAPPING)
                if row["category_folder"]=="Broken End" and {cat for cat,_ in annotations}!={3}:
                    raise ValueError("Reviewed Broken End image has unexpected categories")
                if row["category_folder"]=="Hole" and {cat for cat,_ in annotations}!={1}:
                    raise ValueError("Reviewed Hole image has unexpected categories")
                if row["category_folder"] not in {"Hole","Broken End"}:
                    raise ValueError("Unverified class in factory review")
                slug = re.sub(r"[^a-z0-9]+","-",name).strip("-")
                item = {"output":f"train/images/factory-{slug}.jpg","split":"train","source":"Fabric Anomaly Recognition",
                        "source_path":row["image"],"group":"factory-unverified-capture",
                        "review":review[name]}
                store(item,data,label_bytes(annotations))
                factory_hashes.append(fp[1][0])
                factory_views.append(fp[2][0])
                factory_pixels[fp[0]] = name
                factory_train.append(row)

            for item in baseline_subset(roots):
                path = item["output"]
                old_label = str(PurePosixPath(path.replace("/images/","/labels/")).with_suffix(".txt"))
                view = {**item,"output":path.replace("train/","baseline_train/",1),
                        "split":"baseline_train","native":None,"removal_line":None}
                data = original.read("fabrid/"+path)
                label = original.read("fabrid/"+old_label)
                store(view,data,label)
            out.writestr("weights/yolov8s.pt",base.read("weights/yolov8s.pt"))
            config = {"train":"train/images","val":"valid/images","test":"test/images","names":list(NAMES)}
            data_yaml = yaml.safe_dump(config,sort_keys=False)
            out.writestr("data.yaml",data_yaml)
            out.writestr("SOURCES.md",SOURCES)
            payload = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in manifest).encode()
            manifest_sha = sha(payload)
            out.writestr("manifest.jsonl",payload,compress_type=ZIP_DEFLATED)
            for row in manifest:
                split = stats.setdefault(row["split"],{})
                entry = split.setdefault(row["source"],{"images":0,"clean":0,"native_originals":0,
                    "images_by_class":dict.fromkeys(NAMES,0),"boxes_by_class":dict.fromkeys(NAMES,0),
                    "dimensions":{},"capture_groups":{}})
                entry["images"] += 1
                entry["clean"] += row["clean"]
                entry["native_originals"] += bool(row.get("native"))
                dim = f"{row['width']}x{row['height']}"
                entry["dimensions"][dim] = entry["dimensions"].get(dim,0)+1
                group = row["group"]
                entry["capture_groups"][group] = entry["capture_groups"].get(group,0)+1
                for cat in set(row["classes"]):
                    entry["images_by_class"][NAMES[cat]] += 1
                for cat in row["classes"]:
                    entry["boxes_by_class"][NAMES[cat]] += 1
            evidence = {"dataset":"FiberVision Combined V1", "source_sha256":{key:file_sha(path) for key,path in paths.items()},
                        "manifest_sha256":manifest_sha,"weights_sha256":WEIGHTS_SHA,"splits":stats,
                        "factory":{"inventory":{f"{a} | {b}":n for (a,b),n in Counter(
                            (r["category_folder"],r["status"]) for r in factory_inventory["rows"]).items()},
                            "orphan_labels":factory_inventory["orphan_labels"],"reviewed_for_inclusion":len(required),
                            "admitted":len(factory_train),"review_duplicate_exclusions":factory_hold,
                            "all_factory_vs_fabrid_duplicate_candidates":factory_duplicate_screen,
                            "validation":"No verified factory capture grouping in delivered archive"},
                        "native_training_fallbacks_due_to_duplicate_candidates":native_fallback,
                        "base_training_exclusions_against_benchmarks":train_exclusions,
                        "held_out_isolation":"FabriD valid and test must remain byte-identical",
                        "dedup_method":"Decoded exact SHA-256 plus D4-rotated/mirrored DCT pHash <=8 and 32px RGB MAE <=7; supplementary internal <=10 and <=10",
                        "reviewed_needle_chains":sorted(CHAIN_REVIEWED)}
            out.writestr("statistics.json",json.dumps(evidence,indent=2),compress_type=ZIP_DEFLATED)

    verify_combined(pending,paths["base"])
    pending.replace(target)
    (output/"data.yaml").write_text(data_yaml,encoding="utf-8")
    dump(output/"statistics.json",evidence)
    (output/(target.name+".sha256")).write_text(f"{file_sha(target)}  {target.name}\n",encoding="ascii")
    print(f"Verified {target.name}: {len(manifest)} rows (160 baseline-only), {len(factory_train)} factory images",flush=True)


def verify_combined(path, base_path):
    with ZipFile(path) as combined, ZipFile(base_path) as base:
        manifest = [json.loads(line) for line in combined.read("manifest.jsonl").splitlines()]
        names = combined.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate ZIP member")
        config = yaml.safe_load(combined.read("data.yaml"))
        if config != {"train": "train/images", "val": "valid/images",
                      "test": "test/images", "names": list(NAMES)}:
            raise ValueError("Unexpected combined dataset configuration")
        if sha(combined.read("weights/yolov8s.pt")) != WEIGHTS_SHA:
            raise ValueError("Unexpected official weights SHA-256")
        partitions = defaultdict(set)
        groups = {}
        for row in manifest:
            image, label = combined.read(row["output"]), combined.read(row["label"])
            if (sha(image),sha(label)) != (row["image_sha256"],row["label_sha256"]):
                raise ValueError(f"Archive/manifest mismatch for {row['output']}")
            boxes = zip_label(label,{i:i for i in range(4)})
            if [c for c,_ in boxes] != row["classes"] or row["clean"] != (not boxes):
                raise ValueError(f"Incorrect class or clean record for {row['output']}")
            if row["split"] != "baseline_train":
                group = (row["source"], row["group"])
                if groups.setdefault(group,row["split"]) != row["split"]:
                    raise ValueError(f"Capture group crosses splits: {group}")
            if row["split"] in {"valid","test"}:
                for name,payload in ((row["output"],image),(row["label"],label)):
                    if payload != base.read("fabrid/"+name):
                        raise ValueError(f"Original benchmark was changed: {name}")
                    partitions[row["split"]].add(name)
            elif row["split"] == "baseline_train":
                for name,payload in ((row["output"],image),(row["label"],label)):
                    if payload != base.read("fabrid/"+name.replace("baseline_train/","train/",1)):
                        raise ValueError(f"Baseline-only member was changed: {name}")
            elif row["source"] == "FabriD V5":
                original_label = base.read("fabrid/"+row["label"])
                corrected = b"".join(line for i,line in enumerate(original_label.splitlines(keepends=True),1)
                                     if i != row["removal_line"])
                expected_boxes = zip_label(corrected,{i:i for i in range(4)})
                if [cat for cat,_ in expected_boxes] != row["classes"]:
                    raise ValueError(f"Unexpected FabriD training label inventory: {row['label']}")
                original_image = base.read("fabrid/"+row["output"])
                if row["native"]:
                    with Image.open(io.BytesIO(original_image)) as source:
                        if source.width*source.height >= row["width"]*row["height"]:
                            raise ValueError(f"Native replacement did not add source pixels: {row['output']}")
                elif original_image != image or corrected != label:
                    raise ValueError(f"FabriD fallback differs from its corrected archived bytes: {row['output']}")
        for split in ("valid","test"):
            expected = {name.removeprefix("fabrid/") for name in base.namelist()
                        if name.startswith(f"fabrid/{split}/") and not name.endswith("/")}
            if expected != partitions[split]:
                raise ValueError(f"Original {split} membership differs")
        corrections = {PurePosixPath(r["output"]).stem:r["removal_line"] for r in manifest
                       if r["split"]=="train" and r.get("removal_line")}
        if corrections != REMOVALS:
            raise ValueError("Confirmed correction inventory differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inspect", "fabrid", "build", "verify"))
    parser.add_argument("--datasets", type=Path, default=Path("D:/FiberVision_Datasets"))
    parser.add_argument("--output", type=Path, default=ROOT/"dashboard/runtime/combined-v1")
    parser.add_argument("--review", type=Path, default=ROOT/"docs/fabrid-accuracy/factory-combined-v1-review.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    paths = archive_paths(args.datasets)
    if args.stage == "inspect":
        inspect_factory(paths["factory"], args.output)
    elif args.stage == "fabrid":
        rebuild_fabrid(paths,args.output)
    elif args.stage == "build":
        build_combined(paths,args.output,json.loads(args.review.read_bytes()))
    else:
        verify_combined(args.output/"fibervision-combined-v1.zip",paths["base"])
        print("Archive membership, manifest hashes, corrections, and frozen benchmarks verified.")


if __name__ == "__main__":
    main()
