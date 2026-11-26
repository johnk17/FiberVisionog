import json

import pytest

from backend.garment_review import parse_findings
from training.finished_garment import capture_identity, targets
from training.thread_scan import tile_origins


def test_visual_review_converts_grounding_to_source_pixels_and_deduplicates():
    item = {"label": "loose_thread", "bbox_2d": [100, 250, 300, 375]}
    assert parse_findings(json.dumps([item, item]), 1000, 800) == [
        {"label": "Loose thread", "box": [100, 200, 300, 300]}
    ]
    assert parse_findings("[]", 1000, 800) == []


def test_review_filters_edge_to_edge_lines_but_accepts_one_sided_strands():
    spanning = {"label": "loose_thread", "bbox_2d": [0, 300, 1000, 350]}
    localized = {"label": "loose_thread", "bbox_2d": [850, 250, 1000, 375]}
    assert parse_findings(json.dumps([spanning, localized]), 1000, 800) == [
        {"label": "Loose thread", "box": [850, 200, 1000, 300]}
    ]


def test_review_suppresses_periodic_adjacent_stitches_only():
    row = [{"label": "loose_thread", "bbox_2d": [x, 550, x+45, 585]} for x in (400, 445, 490)]
    strand = {"label": "loose_thread", "bbox_2d": [400, 750, 490, 800]}
    assert parse_findings(json.dumps([*row, strand]), 1000, 1000) == [
        {"label": "Loose thread", "box": [400, 750, 490, 800]}
    ]


@pytest.mark.parametrize("box", [[-1, 0, 30, 40], [10, 50, 30, 40], [0, 0, 3.5, 4], [0, 0, 1001, 500]])
def test_visual_review_rejects_invalid_model_coordinates(box):
    with pytest.raises(ValueError):
        parse_findings(json.dumps([{"label": "loose_thread", "bbox_2d": box}]), 480, 640)


def test_garment_derivatives_share_capture_identity():
    assert capture_identity("IMG_20240d508_115106_jpg.rf.variant.jpg") == ("115106", "115")
    assert capture_identity("IMG_0287_augmented_2_jpg.rf.other.jpg") == ("0287", "02")


def test_garment_tiles_retain_source_coverage_and_skip_truncated_training_boxes():
    assert tile_origins(1000, 400).tolist() == [0, 300, 600]
    assert not targets([(100, 100, 100, 100)], (150, 50, 400, 400))
    assert targets([(100, 100, 100, 100)], (50, 50, 250, 250)) == ["0 0.500000000 0.500000000 0.500000000 0.500000000"]
