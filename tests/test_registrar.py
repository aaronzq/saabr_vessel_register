import csv
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from vessel_register import RegistrationSettings, VesselRegistrar, register, write_plane
from vessel_register import registrar as application
from vessel_register.cli import main


@pytest.fixture
def image():
    return np.random.default_rng(9).integers(0, 256, (144, 160), dtype=np.uint8)


@pytest.mark.parametrize(("count", "method"), [(0, "phase"), (3, "phase"), (4, "sift")])
def test_final_inlier_cutoff(image, count, method, monkeypatch):
    xy = np.array([[20, 20], [30, 80], [50, 32], [90, 45]], dtype=float)[:count]
    # Five tentative pairs can still have only three inliers.
    src = np.vstack([xy, [[100, 110], [30, 12]]])
    dst = np.vstack([xy, [[12, 110], [120, 100]]])
    monkeypatch.setattr(application, "match_features", lambda moving, fixed: (src, dst))
    result = VesselRegistrar(image).register(image)
    assert result.method == method and result.sift_inliers == count
    assert result.success and result.transform.dx == result.transform.dy == 0
    assert result.overlap_fraction == 1 and result.pearson_r == pytest.approx(1)
    if method == "phase":
        assert result.inlier_rms_px is None and result.fallback_reason
        baseline = register(image, image)
        assert result.phase.candidates == baseline.candidates
    else:
        assert result.inlier_rms_px == 0 and result.phase is None


def test_cache_replacement_and_retry(image, monkeypatch):
    registrar = VesselRegistrar()
    with pytest.raises(RuntimeError, match="reference"):
        registrar.register(image)
    calls = []
    real_prepare = application._prepare_image
    real_detect = application.detect_features

    def prepare(*args):
        calls.append("prepare")
        return real_prepare(*args)

    def detect(im):
        calls.append("detect")
        return real_detect(im)

    monkeypatch.setattr(application, "_prepare_image", prepare)
    monkeypatch.setattr(application, "detect_features", detect)
    registrar.set_reference(image)
    for _ in range(2):
        assert registrar.register(image).method == "sift"
    assert calls == ["prepare", "detect"] * 3
    with pytest.raises(ValueError):
        registrar.set_reference(np.array([1]))
    assert registrar.register(image).pearson_r == pytest.approx(1)
    with pytest.raises(ValueError, match="dimensions"):
        registrar.register(image[:-1])
    registrar.set_reference(image.T)
    assert registrar.register(image.T).pearson_r == pytest.approx(1)


def test_cache_owns_reference_when_correction_is_disabled(image):
    reference = image.copy()
    registrar = VesselRegistrar(reference, settings=RegistrationSettings(subtract_background=False))
    reference.fill(0)
    assert registrar.register(image).pearson_r == pytest.approx(1)


def test_constant_pair_explicit_failure(image):
    flat = np.zeros_like(image)
    result = VesselRegistrar(flat).register(flat)
    assert not result.success
    assert result.method is result.transform is result.pearson_r is result.overlap_fraction is None
    assert result.sift_inliers == 0 and result.inlier_rms_px is None
    assert result.phase.best is None and result.fallback_reason


def test_concurrent_calls_with_parallel_background(image):
    registrar = VesselRegistrar(image, background_workers=2)
    moves = [image, np.rot90(image, 2)]
    serial = VesselRegistrar(image)
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(registrar.register, moves))
    assert [r.summary() for r in results] == [serial.register(m).summary() for m in moves]


@pytest.mark.parametrize("options", [{"background_workers": 0}, {"background_workers": 1.5},
                                     {"min_sift_inliers": 2}, {"min_sift_inliers": True}])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        VesselRegistrar(**options)


def test_default_cli_processes_a_batch(image, tmp_path):
    ref = tmp_path / "ref.tif"
    blank = tmp_path / "blank.tif"
    write_plane(ref, image)
    write_plane(blank, np.zeros_like(image))
    out = tmp_path / "out.csv"
    detail = tmp_path / "out.json"
    assert main([str(ref), str(blank), str(ref), "--background-workers", "2", "--csv", str(out),
                 "--json", str(detail)]) == 1
    with out.open() as stream:
        failed, good = csv.DictReader(stream)
    assert failed["fallback_reason"] and not failed["angle_deg"]
    assert good["method"] == "sift" and float(good["inlier_rms_px"]) < 1e-6
    assert json.loads(detail.read_text())["results"][str(ref)]["summary"]["sift_inliers"] >= 4
