from backend.geometry import suppress_duplicates
from backend.reporting import photo_summary


def instance(box, confidence=.4, class_id=2, polygon=None):
    row = {"box": box, "confidence": confidence, "class_name": "Stain", "class_id": class_id}
    if polygon:
        row["polygons"] = [polygon]
    return row


def test_nested_stain_predictions_keep_one_rectangle():
    partial = instance([265.13, 128.67, 307.92, 202.22], .19728)
    broader = instance([238.46, 115.91, 309.31, 220.40], .19592)
    nearby = instance([180, 120, 245, 205], .3)
    other_class = instance(broader["box"], .2, class_id=1)
    assert suppress_duplicates([partial, broader, nearby, other_class]) == [nearby, other_class, broader]


def test_learned_outline_replaces_fragment_and_reports_coverage():
    triangle = instance([10, 10, 29, 29], .25, polygon=[[10, 10], [29, 10], [29, 29]])
    box = instance([17, 12, 27, 16], .6)
    selected = suppress_duplicates([box, triangle])
    assert selected == [triangle]
    report = photo_summary(selected, 100, 100, .2, False)
    assert report["masked_detections"] == 1
    assert report["segmented_coverage_fraction"] == .021
    assert report["segmented_coverage_fraction"] < report["box_footprint_fraction"]


def test_stain_mask_replaces_the_looser_box_for_the_same_instance():
    mask = instance([14, 14, 87, 87], .39, polygon=[[50, 14], [87, 50], [50, 87], [14, 50]])
    box = instance([5, 5, 96, 96], .27)
    assert suppress_duplicates([box, mask]) == [mask]
