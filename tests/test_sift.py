import numpy as np
import pytest

pytest.importorskip("cv2")
from vessel_register.sift import fit_rigid, register_sift


def test_rigid_consensus_uses_image_center_and_discards_outliers():
    shape = (181, 262)
    center = (np.array(shape[::-1]) - 1) / 2
    rng = np.random.default_rng(3)
    src = rng.uniform(20, 150, (36, 2))
    angle = np.deg2rad(37)
    turn = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    dst = (src - center) @ turn.T + center + [19, -13]
    dst[-10:] += 40
    result = fit_rigid(src, dst, shape)
    assert result.transform.angle_deg == pytest.approx(37)
    assert (result.transform.dx, result.transform.dy) == (19, -13)
    assert result.inliers.sum() == 26


def test_no_features_returns_no_transform():
    image = np.zeros((128, 128), dtype=np.uint16)
    result = register_sift(image, image)
    assert result.transform is None
    assert len(result.inliers) == 0


def test_sift_recovers_quarter_turn():
    rng = np.random.default_rng(13)
    ref = rng.integers(0, 256, (256, 256), dtype=np.uint8)
    result = register_sift(ref, np.rot90(ref, -1))
    assert result.transform.angle_deg == pytest.approx(90, abs=0.2)
    assert (result.transform.dx, result.transform.dy) == (0, 0)
