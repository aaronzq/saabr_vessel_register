import csv
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

from vessel_register import RegistrationSettings, read_plane, register, register_files, warp_to_reference
from vessel_register.cli import main as cli_main

DATA = Path(__file__).resolve().parents[1] / "Data"


def texture(shape, seed=0):
    rng = np.random.default_rng(seed)
    smooth = ndi.gaussian_filter(rng.normal(size=shape), 1)
    smooth = (smooth - smooth.min()) / np.ptp(smooth)
    return (smooth * 200 + 20).astype(np.float32)


@pytest.mark.parametrize("ox, oy", [(37, -21), (-50, 64), (0, 0)])
def test_recovers_integer_shift(ox, oy):
    big = texture((512, 512))
    n = 256
    y0, x0 = 100, 100
    reference = big[y0:y0 + n, x0:x0 + n]
    moving = big[y0 + oy:y0 + oy + n, x0 + ox:x0 + ox + n]
    result = register(reference, moving, RegistrationSettings(subtract_background=False))
    assert result.success
    assert (result.best.angle_deg, result.best.dx, result.best.dy) == (0.0, ox, oy)
    assert result.best.pearson_r == pytest.approx(1.0)


def test_recovers_quarter_turn_and_shift():
    big = texture((400, 400), seed=3)
    n = 256
    reference = big[100:356, 100:356]
    # Rotate by -90 degrees, so +90 degrees maps the moving image back onto the reference.
    moving = np.ascontiguousarray(np.rot90(big[110:366, 80:336], -1))
    result = register(reference, moving, RegistrationSettings(subtract_background=False))
    assert (result.best.angle_deg, result.best.dx, result.best.dy) == (90.0, -20, 10)
    aligned, valid = warp_to_reference(moving, result.best.angle_deg, result.best.dx, result.best.dy, (n, n))
    np.testing.assert_allclose(aligned[valid], reference[valid])
    assert valid.mean() > 0.5


def test_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        register(np.zeros((64, 64), np.uint8), np.zeros((64, 63), np.uint8))


needs_data = pytest.mark.skipif(not (DATA / "Simulation" / "ground_truth.csv").is_file(),
                                reason="Simulation dataset is not in Data/")


@needs_data
@pytest.mark.parametrize("name", ["Variants1.tif", "Variants3.tif", "Variants9.tif", "Variants10.tif",
                                  "Variants50.tif", "Variants150.tif"])
def test_simulation_ground_truth(name):
    truth = {row["filename"]: row for row in csv.DictReader(open(DATA / "Simulation" / "ground_truth.csv"))}[name]
    result = register_files(DATA / "Simulation" / "Ref1.tif", DATA / "Simulation" / name)
    best = result.best
    angle_error = (best.angle_deg - float(truth["variant_to_ref_rotation_deg_ccw"]) + 180) % 360 - 180
    assert abs(angle_error) <= 0.15
    assert abs(best.dx - float(truth["variant_to_ref_dx_px"])) <= 1
    assert abs(best.dy - float(truth["variant_to_ref_dy_px"])) <= 1


@needs_data
def test_walkthrough_example_result():
    """The notebook's saved example selects this transform."""
    result = register_files(DATA / "Simulation" / "Ref1.tif", DATA / "Simulation" / "Variants10.tif")
    best = result.best
    assert (best.angle_deg, best.dx, best.dy, best.overlap_pixels) == (45.0, 365, -83, 622188)
    assert best.pearson_r == pytest.approx(0.9655993208606343, abs=1e-12)
    assert len(result.candidates) == 97 and sum(c.eligible for c in result.candidates) == 49


@needs_data
def test_cli_writes_outputs(tmp_path):
    ref = DATA / "Simulation" / "Ref1.tif"
    moving = DATA / "Simulation" / "Variants10.tif"
    code = cli_main([str(ref), str(moving), "--phase-only", "--csv", str(tmp_path / "out.csv"),
                     "--json", str(tmp_path / "out.json"), "--aligned-dir", str(tmp_path / "aligned")])
    assert code == 0
    row = next(csv.DictReader(open(tmp_path / "out.csv")))
    assert (float(row["angle_deg"]), int(row["dx_px"]), int(row["dy_px"])) == (45.0, 365, -83)
    aligned = read_plane(tmp_path / "aligned" / "Variants10_aligned.tif")
    assert aligned.shape == read_plane(ref).shape
