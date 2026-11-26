"""Create an annotation-preserving, class-balanced fine-tuning set for small defects."""

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
import yaml

from .fit import write_json


def pixel_boxes(row, width, height):
    return [(name, (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
            for name, x, y, w, h in row["boxes"]]


def detail_crop(image, row, target_class):
    width, height = image.size
    if min(width, height) < 360:
        return
    boxes = pixel_boxes(row, width, height)
    targets = [box for box in boxes if box[0] == target_class]
    _, x1, y1, x2, y2 = min(targets, key=lambda box: (box[3]-box[1])*(box[4]-box[2]))
    extent = max(x2-x1, y2-y1)
    side = round(max(144, 3.4*extent, min(width, height)*.46))
    if side >= .84 * min(width, height):
        return
    left = max(0, min(width-side, round((x1+x2-side)/2)))
    top = max(0, min(height-side, round((y1+y2-side)/2)))
    right, bottom = left+side, top+side
    local = []
    for name, a, b, c, d in boxes:
        if c <= left or d <= top or a >= right or b >= bottom:
            continue
        if a < left or b < top or c > right or d > bottom:
            return
        local.append((name, ((a+c)/2-left)/side, ((b+d)/2-top)/side, (c-a)/side, (d-b)/side))
    if local:
        return image.crop((left, top, right, bottom)), local, [left, top, right, bottom]


def prepare(previous, output, seed):
    audit = json.loads((previous / "audit.json").read_text())
    names = audit["class_names"]
    rows = [json.loads(line) for line in (previous / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    population = [row for row in rows if row["output"] and row["split"] == "train"]
    strata = defaultdict(list)
    for row in population:
        for name in {box[0] for box in row["boxes"]} or {"DefectFree"}:
            strata[name].append(row)
    generator = random.Random(seed)
    output.mkdir(parents=True)
    for split in ("train", "valid", "test"):
        for folder in ("images", "labels"):
            (output / split / folder).mkdir(parents=True)
    selected, derived = {}, []
    for name in [*names, "DefectFree"]:
        group = generator.sample(strata[name], len(strata[name]))
        full_cap = 150 if name == "DefectFree" else 135
        selected.update((row["output"], row) for row in group[:full_cap])
        if name == "DefectFree":
            continue
        added = 0
        for row in group:
            with Image.open(previous / row["output"]) as image:
                crop = detail_crop(image, row, name)
                if crop is None:
                    continue
                tile, boxes, region = crop
                digest = hashlib.sha256(f"{row['digest']}:{region}".encode()).hexdigest()
                filename = f"train/images/detail-{digest[:24]}.jpg"
                if (output / filename).exists():
                    continue
                tile.save(output / filename, quality=95)
            label_path = output / filename.replace("/images/", "/labels/").replace(".jpg", ".txt")
            label_path.write_text("".join(f"{names.index(kind)} " + " ".join(f"{v:.9f}" for v in values) + "\n"
                                         for kind, *values in boxes), encoding="utf-8")
            derived.append({**row, "output": filename, "boxes": boxes, "source": f"{row['source']}-detail",
                            "digest": hashlib.sha256((output / filename).read_bytes()).hexdigest(),
                            "label_hash": hashlib.sha256(label_path.read_bytes()).hexdigest(),
                            "pixel_hash": None, "perceptual_hash": None, "parent": row["output"], "crop": region})
            added += 1
            if added >= 45:
                break
    preserved = [row for row in rows if row["output"] and row["split"] != "train"]
    for row in [*preserved, *selected.values()]:
        file = row["output"]
        annotation = file.replace("/images/", "/labels/").replace(".jpg", ".txt")
        shutil.copy2(previous / file, output / file)
        shutil.copy2(previous / annotation, output / annotation)
    train = [*selected.values(), *derived]
    manifest = "".join(json.dumps(row) + "\n" for row in [*train, *preserved])
    (output / "manifest.jsonl").write_text(manifest, encoding="utf-8")
    audit["dataset_version"] = hashlib.sha256(manifest.encode()).hexdigest()
    audit["counts"]["train"] = {
        "accepted": len(train), "clean": sum(row["clean"] for row in train),
        "images_per_class": Counter(name for row in train for name in {box[0] for box in row["boxes"]}),
        "instances": Counter(box[0] for row in train for box in row["boxes"]),
    }
    sources = defaultdict(Counter)
    for row in [*train, *preserved]:
        sources[row["source"]][row["split"]] += 1
    audit["source_counts"] = sources
    audit["fine_tuning"] = {"original_training_images": len(selected), "derived_detail_crops": len(derived),
                            "seed": seed, "validation_and_test": "Identical to the starting model."}
    write_json(output / "audit.json", audit)
    (output / "data.yaml").write_text(yaml.safe_dump({"path": output.resolve().as_posix(), "train": "train/images",
        "val": "valid/images", "test": "test/images", "names": dict(enumerate(names))}), encoding="utf-8")
    print(json.dumps({"train": audit["counts"]["train"], "detail": audit["fine_tuning"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.dataset, args.output, args.seed)
