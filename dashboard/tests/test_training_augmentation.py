import numpy as np
import pytest

from training.fit import QuarterTurns


@pytest.mark.parametrize(("draw", "expected"), [(.1, [20, 10, 35, 40]), (.9, [5, 40, 20, 70])])
def test_quarter_turn_keeps_box_on_the_same_pixels(monkeypatch, draw, expected):
    from ultralytics.utils.instance import Instances

    image = np.zeros((40, 80, 3), dtype=np.uint8)
    image[5:20, 10:40] = 255
    box = np.array([[10/80, 5/40, 40/80, 20/40]], dtype=np.float32)
    instances = Instances(box, bbox_format="xyxy", normalized=True)
    choices = iter((0, draw))
    monkeypatch.setattr(np.random, "random", lambda: next(choices))

    labels = QuarterTurns(1)({"img": image, "instances": instances})

    np.testing.assert_allclose(instances.bboxes, [expected])
    x1, y1, x2, y2 = expected
    assert labels["resized_shape"] == (80, 40)
    assert labels["img"][y1:y2, x1:x2].all()
    assert np.count_nonzero(labels["img"]) == 30 * 15 * 3
