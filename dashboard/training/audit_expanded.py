"""Check expanded split isolation and render source-by-class annotation samples."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .fit import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior-manifest", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.root / "combined-yolo"
    rows = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    included = [row for row in rows if not row["exclusion"]]
    dimensions = defaultdict(Counter)

    def resolution(row):
        with Image.open(dataset / row["output"]) as image:
            return row["source"], f"{image.width}x{image.height}"

    with ThreadPoolExecutor(max_workers=4) as pool:
        for source, size in pool.map(resolution, included):
            dimensions[source][size] += 1
    groups, reviewed, excluded = defaultdict(set), defaultdict(list), defaultdict(Counter)
    normal = []
    for row in rows:
        if row["exclusion"]:
            excluded[row["source"]][row["exclusion"].split(":", 1)[0]] += 1
            continue
        if row["group"]:
            groups[row["source"], row["group"]].add(row["split"])
        tags = sorted({box[0] for box in row["boxes"]}) or ["Verified clean"]
        for tag in tags:
            reviewed[row["source"], tag].append(row)
        if row["clean"]:
            normal.append(row)
    assert all(len(values) == 1 for values in groups.values()), "A verified physical group crosses splits"
    assert len({row["pixel_hash"] for row in included}) == len(included), "Exact pixel duplicate survived"
    prior = json.loads(args.prior_manifest.read_text(encoding="utf-8"))
    legacy = {row["image_sha256"] for row in prior if row["split"] == "test" and not row["excluded"]}
    leaked = legacy & {row["digest"] for row in included if row["split"] != "test"}
    assert not leaked, "Legacy test image leaked into development split"
    benchmark = args.root / "loose-thread-benchmark/test/images"
    loose = {hashlib.sha256(path.read_bytes()).hexdigest() for path in benchmark.iterdir() if path.is_file()}
    assert not loose & {row["digest"] for row in included}, "External loose-tail test image leaked into combined dataset"

    examples = defaultdict(list)
    for (source, tag), candidates in sorted(reviewed.items()):
        examples[source].append((tag, candidates[len(candidates) // 2]))
    for source, examples_by_tag in examples.items():
        sheet = Image.new("RGB", (1000, ((len(examples_by_tag) + 3) // 4) * 210), "#17221d")
        draw = ImageDraw.Draw(sheet)
        for index, (tag, row) in enumerate(examples_by_tag):
            x, y = index % 4 * 250, index // 4 * 210
            with Image.open(dataset / row["output"]) as image:
                thumbnail = ImageOps.contain(image.convert("RGB"), (242, 178))
            sheet.paste(thumbnail, (x, y + 26))
            draw.text((x + 3, y + 4), f"{tag}  ·  {row['split']}", fill="white")
            for label, bx, by, bw, bh in row["boxes"]:
                draw.rectangle((x+(bx-bw/2)*thumbnail.width, y+26+(by-bh/2)*thumbnail.height,
                                x+(bx+bw/2)*thumbnail.width, y+26+(by+bh/2)*thumbnail.height),
                               outline="#77ffc2" if label == tag else "#f8c493", width=2)
        sheet.save(args.root / "review" / f"{source}-review.jpg", quality=93)

    with (args.root / "normal/index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("source", "split", "relative_image", "group"))
        for row in normal:
            writer.writerow((row["source"], row["split"], "../combined-yolo/" + row["output"], row["group"]))
    for source in {row["source"] for row in normal}:
        for split in ("train", "valid", "test"):
            examples_for_split = [row for row in normal if row["source"] == source and row["split"] == split]
            for row in examples_for_split[:3]:
                path = dataset / row["output"]
                link = args.root / "normal" / source / split / path.name
                link.parent.mkdir(parents=True, exist_ok=True)
                if not link.exists():
                    os.link(path, link)
    audit = json.loads((dataset / "audit.json").read_text(encoding="utf-8"))
    splits = ("train", "valid", "test")
    with (args.root / "audit/class-counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", *(f"{split}_{key}" for split in splits for key in ("images", "annotations"))])
        for name in audit["class_names"]:
            writer.writerow([name, *(audit["counts"][split][key].get(name, 0) for split in splits
                                    for key in ("images_per_class", "instances"))])
    write_json(args.root / "audit/verification.json", {
        "included": len(included), "verified_normal": dict(Counter(row["split"] for row in normal)),
        "legacy_independent_test_images": len(legacy), "legacy_exact_leakage": len(leaked),
        "external_loose_thread_images": len(loose), "external_exact_leakage": 0,
        "verified_source_groups": len(groups), "excluded": excluded,
        "prepared_source_dimensions": dimensions,
        "review_sheet_sources": sorted(examples),
    })


if __name__ == "__main__":
    main()
