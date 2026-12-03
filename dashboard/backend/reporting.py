"""Calculate repeatable summaries and optionally apply operator grading rules."""

import json
from collections import Counter
import cv2
import numpy as np

from .config import GRADE_RULES
from .geometry import contour_arrays


def union_area(boxes):
    boundaries = sorted({x for box in boxes for x in (box[0], box[2])})
    area = 0
    for left, right in zip(boundaries, boundaries[1:]):
        intervals = sorted((y1, y2) for x1, y1, x2, y2 in boxes if x1 < right and x2 > left)
        top = bottom = 0
        covered = 0
        for low, high in intervals:
            if low > bottom:
                covered += bottom-top
                top, bottom = low, high
            else:
                bottom = max(bottom, high)
        covered += bottom-top
        area += covered * (right-left)
    return area


def grade(assessment):
    if not GRADE_RULES.is_file() or assessment["status"] == "review":
        return None
    profile = json.loads(GRADE_RULES.read_text(encoding="utf-8"))
    for rule in profile["grades"]:
        if rule.get("status") not in (None, assessment["status"]):
            continue
        if assessment["defect_count"] > rule.get("max_defects", float("inf")):
            continue
        footprint = assessment.get("box_footprint_fraction")
        if "max_box_footprint_fraction" in rule and (
            footprint is None or footprint > rule["max_box_footprint_fraction"]
        ):
            continue
        return {"name": rule["name"], "profile": profile["name"]}
    return None


def summarize(class_counts, qualified, *, clean=False, footprint=None, pixels=None, review_only=False):
    count = sum(class_counts.values())
    status = "review"
    if not review_only:
        status = "defective" if qualified else "defect_free" if clean and not count else "review"
    result = {
        "status": status, "defect_count": count, "class_counts": dict(class_counts),
        "qualified_detections": qualified, "box_footprint_fraction": footprint,
        "segmented_coverage_fraction": None,
        "defects_per_megapixel": count * 1e6 / pixels if pixels else None,
    }
    result["grade"] = grade(result)
    return result


def photo_summary(detections, width, height, validated_threshold, clean, *, review_only=False):
    counts = Counter(detection["class_name"] for detection in detections)
    qualified = sum(validated_threshold is None or row["confidence"] >= validated_threshold for row in detections)
    pixels = width * height
    footprint = union_area([detection["box"] for detection in detections]) / pixels
    result = summarize(counts, qualified, clean=clean, footprint=footprint, pixels=pixels, review_only=review_only)
    masked = [detection for detection in detections if detection.get("polygons")]
    if masked:
        union = np.zeros((height, width), dtype=np.uint8)
        for detection in masked:
            points = contour_arrays(detection)
            x, y, w, h = cv2.boundingRect(np.concatenate(points))
            x, y = max(0, min(x, width)), max(0, min(y, height))
            w, h = min(w, width-x), min(h, height-y)
            if w and h:
                patch = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(patch, points, 1, offset=(-x, -y))
                roi = union[y:y+h, x:x+w]
                np.bitwise_or(roi, patch, out=roi)
        result["segmented_coverage_fraction"] = cv2.countNonZero(union) / pixels
        result["masked_detections"] = len(masked)
    return result
