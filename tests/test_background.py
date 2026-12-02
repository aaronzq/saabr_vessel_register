from pathlib import Path

import numpy as np
import pytest

from vessel_register import sliding_paraboloid, subtract_background

FIXTURE = Path(__file__).with_name("data") / "imagej_background.npz"


@pytest.fixture(scope="module")
def imagej():
    return np.load(FIXTURE)


@pytest.mark.parametrize("name", ["u8", "u16", "f32"])
@pytest.mark.parametrize("k", range(5))
@pytest.mark.parametrize("workers", [1, 3])
def test_matches_imagej_exactly(imagej, name, k, workers):
    radius, light, smooth, corners = imagej["settings"][k]
    result = sliding_paraboloid(imagej[f"{name}/input"], radius, light_background=bool(light),
                                presmooth=bool(smooth), correct_corners=bool(corners), workers=workers)
    for output in ("background", "corrected"):
        expected = imagej[f"{name}/{k}/{output}"]
        actual = getattr(result, output)
        assert actual.dtype == expected.dtype.newbyteorder("=")
        np.testing.assert_array_equal(actual, expected)


def test_flat_image_has_flat_background():
    image = np.full((40, 50), 1000, np.uint16)
    result = sliding_paraboloid(image, 10)
    np.testing.assert_array_equal(result.background, image)
    np.testing.assert_array_equal(result.corrected, 0)


def test_subtract_background_returns_corrected():
    rng = np.random.default_rng(1)
    image = rng.integers(0, 255, (30, 33)).astype(np.uint8)
    np.testing.assert_array_equal(subtract_background(image, 8), sliding_paraboloid(image, 8).corrected)


def test_input_is_not_changed():
    image = np.arange(20 * 25, dtype=np.float32).reshape(20, 25)
    copy = image.copy()
    sliding_paraboloid(image, 5)
    np.testing.assert_array_equal(image, copy)


@pytest.mark.parametrize("bad", [np.zeros((5,), np.uint8), np.zeros((4, 4), np.int32), np.zeros((2, 9), np.uint8)])
def test_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        sliding_paraboloid(bad, 5)
