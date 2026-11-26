"""Geometry for model-predicted instances."""

import cv2
import numpy as np


def contour_arrays(instance):
    return [np.rint(polygon).astype(np.int32) for polygon in instance.get("polygons", ())]


def compact_frame_instances(instances):
    return [
        {**{key: value for key, value in row.items() if key != "polygons"},
         "geometry": "mask" if row.get("polygons") else "box"}
        for row in instances
    ]


def instance_bounds(left, right):
    low = np.minimum(left[:2], right[:2])
    high = np.maximum(left[2:], right[2:])
    return low, high


def mask_overlap(left, right):
    low, high = instance_bounds(np.asarray(left["box"]), np.asarray(right["box"]))
    scale = min(1., 128 / max(1., float(max(high - low))))
    width, height = np.ceil((high - low) * scale).astype(int) + 3
    masks = []
    for instance in (left, right):
        mask = np.zeros((height, width), dtype=np.uint8)
        polygons = instance.get("polygons")
        if not polygons:
            x1, y1, x2, y2 = instance["box"]
            polygons = [[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]]
        points = [np.rint((np.asarray(polygon) - low) * scale).astype(np.int32) for polygon in polygons]
        cv2.fillPoly(mask, points, 1)
        masks.append(mask)
    a, b = masks
    return int((a & b).sum()), int(a.sum()), int(b.sum())


def duplicate(left, right):
    if left["class_id"] != right["class_id"]:
        return False
    a, b = (np.asarray(row["box"]) for row in (left, right))
    intersection = float(np.maximum(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0).prod())
    if not intersection:
        return False
    sizes = [float((box[2:] - box[:2]).prod()) for box in (a, b)]
    masks = bool(left.get("polygons")), bool(right.get("polygons"))
    if any(masks):
        intersection, *sizes = mask_overlap(left, right)
        if masks[0] != masks[1]:
            box_area = sizes[int(masks[0])]
            mask_area = sizes[int(masks[1])]
            return bool(box_area and mask_area and (
                intersection / box_area >= .55
                or (intersection / mask_area >= .9 and mask_area / box_area >= .30)
            ))
    small, big = sorted(sizes)
    if small <= 0 or big <= 0:
        return False
    if intersection / (small + big - intersection) >= .55:
        return True
    centers_close = np.all(np.abs((a[:2] + a[2:] - b[:2] - b[2:]) / 2) <=
                           .25 * np.maximum(a[2:] - a[:2], b[2:] - b[:2]))
    return bool(centers_close and small / big >= .25 and intersection / small >= .9)


def suppress_duplicates(instances):
    def area(row):
        x1, y1, x2, y2 = row["box"]
        return (x2 - x1) * (y2 - y1)

    # Prefer a learned contour. When near-identical scores describe nested
    # rectangles, keep the prediction with the larger reported footprint.
    priority = sorted(instances, key=lambda row: (bool(row.get("polygons")),
                      round(row["confidence"], 2), area(row)), reverse=True)
    kept = []
    for prediction in priority:
        if not any(duplicate(prediction, previous) for previous in kept):
            kept.append(prediction)
    return sorted(kept, key=lambda row: row["confidence"], reverse=True)
