# vessel_register

Register moving grayscale images against a shared reference with `VesselRegistrar`. The class subtracts the background, tries SIFT, and falls back to phase correlation when SIFT has too few supporting pairs.

## Install

```bash
python -m pip install -e .
```

The package uses NumPy, SciPy, tifffile, Numba, and OpenCV. Install the `notebook` extra for the walkthroughs and the `test` extra for tests.

## Register images in an application

```python
from vessel_register import VesselRegistrar, read_plane, warp_to_reference

registrar = VesselRegistrar(min_sift_inliers=4, background_workers=4)
registrar.set_reference(read_plane("Data/Captures/Ref1.tif"))

for name in ["Variants6.tif", "Variants9.tif"]:
    moving = read_plane(f"Data/Captures/{name}")
    result = registrar.register(moving)
    print(name, result.summary())
    if result.success:
        pose = result.transform
        aligned, valid = warp_to_reference(moving, pose.angle_deg, pose.dx, pose.dy, moving.shape)
```

`set_reference()` stores the corrected reference, SIFT feature locations, and descriptors. Each call to `register()` prepares only the moving image. Call `set_reference()` again to replace the reference. You can also pass the initial reference to the constructor. Inputs must be equal-sized 2D arrays of type uint8, uint16, or float32.

### Method selection

1. Subtract the background with a sliding paraboloid. The default radius is 32 pixels.
2. Match SIFT features on the corrected images. Fit a rigid transform with RANSAC.
3. Use SIFT when at least four distinct pairs support the final transform within 3 pixels. Set `min_sift_inliers` to change the cutoff. The fitter requires at least three.
4. Otherwise, run the phase search on the same corrected images. Select the eligible candidate with the highest overlap Pearson correlation.
5. Read `result.success` before using the transform. If both methods fail, `result.method` and `result.transform` are `None`.

A positive angle rotates the moving image counterclockwise around its center. Positive x moves right, and positive y moves down. The integer shifts apply after rotation.

### Alignment measurements

| Output | Meaning |
|---|---|
| `result.method` | The method that supplied the transform, either `"sift"` or `"phase"`. |
| `result.overlap_fraction` | Fraction of the reference area covered by the transformed moving image. The summary also gives a percentage. |
| `result.pearson_r` | Pearson correlation on valid overlapping pixels after background subtraction, with default settings. |
| `result.inlier_rms_px` | RMS distance between matched points after the selected SIFT transform. A phase result has no SIFT RMS. |
| `result.sift_inliers` | Number of supporting pairs from the SIFT attempt. The summary also gives the tentative count. |
| `result.fallback_reason` | Why SIFT triggered the phase search. `result.phase` contains its ranked candidates. |

To inspect the matched locations, use `result.sift.moving_xy[result.sift.inliers]` and `result.sift.reference_xy[result.sift.inliers]`. Rows correspond across the two arrays.

### Background workers

One worker runs serially by default. Set `background_workers=4` to process independent lines within each sweep on up to four CPU threads. The same setting applies to the reference and each moving image. The standalone background functions accept `workers=4`. Pass a `RegistrationSettings` instance as `settings=` to configure the background and phase search.

The existing `register()` and `register_files()` functions run the original phase pipeline. The [phase walkthrough](Registration_walkthrough.ipynb) explains that algorithm.

## Compare SIFT with phase correlation

The walkthrough subtracts the background from both selected images before SIFT. It compares the resulting transform and overlay with phase correlation. [Open the walkthrough](SIFT_walkthrough.ipynb).

```bash
python -m pip install -e ".[sift,notebook]"
```

Both methods report Pearson correlation inside the overlap. For a single pair, call `vessel_register.sift.register_sift(reference, moving)`. Its `transform` field is empty when fewer than three matches support a rigid transform.

## Use from the command line

```bash
python -m vessel_register Data/Simulation/Ref1.tif Data/Simulation/Variants*.tif --csv results.csv
```

The CLI prepares the reference once and uses SIFT first. Set `--min-sift-inliers 4` for the cutoff and `--background-workers 4` for parallel correction. Use `--phase-only` for the original workflow.

Add `--aligned-dir DIR` to save each moving image in the reference frame. Add `--json FILE` to save all candidates. Run `python -m vessel_register --help` for all options.

## Phase fallback

1. Start with the two prepared images.
2. Sample the Fourier magnitudes on polar half-rings in 0.1° steps. Phase-correlate along angle to get up to three rotation peaks. Each peak gives the angles α and α + 180°. A 0° control is always added.
3. At each angle, rotate the moving image and phase-correlate it with the reference. Keep up to three translation peaks, at least 8 px apart.
4. Expand each peak into all periodic shifts that touch the reference.
5. Count overlapping pixels. Score shifts that cover at least 10% of the reference with Pearson correlation. The highest correlation wins.

## Tests

```bash
python -m pytest
```

`tests/data/imagej_background.npz` holds Fiji outputs for small test images, so the background tests run without Fiji. `tests/make_background_fixture.py` rebuilds that file from a local Fiji. The ground-truth tests use `Data/Simulation` and are skipped when it is missing.
