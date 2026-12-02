"""Make tests/data/imagej_background.npz with Fiji's ImageJ 1.54p.

The tests compare the Python port with this file, so they run without Fiji.
Run it again only to refresh the reference outputs:

    python tests/make_background_fixture.py /path/to/Fiji
"""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

OUT = Path(__file__).with_name("data") / "imagej_background.npz"

BRIDGE = """
import ij.IJ; import ij.ImagePlus; import ij.io.FileSaver;
import ij.plugin.filter.BackgroundSubtracter; import ij.process.ImageProcessor;
public class Bridge {
  public static void main(String[] a) {
    double radius = Double.parseDouble(a[1]);
    boolean light = Boolean.parseBoolean(a[2]), smooth = Boolean.parseBoolean(a[3]),
            corners = Boolean.parseBoolean(a[4]);
    ImagePlus input = IJ.openImage(a[0] + ".tif");
    for (boolean bgOnly : new boolean[]{true, false}) {
      ImageProcessor px = input.getProcessor().duplicate();
      new BackgroundSubtracter().rollingBallBackground(px, radius, bgOnly, light, true, smooth, corners);
      String out = a[0] + (bgOnly ? "-bg.tif" : "-cor.tif");
      new FileSaver(new ImagePlus(out, px)).saveAsTiff(out);
    }
  }
}
"""

# radius, light background, presmooth, correct corners
SETTINGS = [(32.0, False, True, True), (32.0, True, True, True), (10.5, False, False, True),
            (50.0, False, True, False), (5.0, True, False, False)]


def test_images():
    rng = np.random.default_rng(20261130)
    y, x = np.mgrid[0:97, 0:131]
    blobs = sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
                for a, cx, cy, s in [(120, 20, 30, 4), (80, 90, 60, 7), (150, 0, 0, 5), (90, 130, 96, 3)])
    field = 40 + 0.4 * x + 0.2 * y + blobs
    return {
        "u8": np.clip(field + rng.normal(0, 6, field.shape), 0, 255).astype(np.uint8),
        "u16": np.clip(field * 200 + rng.normal(0, 900, field.shape), 0, 65535).astype(np.uint16).T.copy(),
        "f32": (field + rng.normal(0, 4, field.shape)).astype(np.float32)[:61, :],
    }


def main(fiji):
    jar = Path(fiji) / "jars" / "ij-1.54p.jar"
    javac = sorted((Path(fiji) / "java").rglob("javac"))[0]
    java = javac.with_name("java")
    arrays = {}
    with TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp / "Bridge.java").write_text(BRIDGE)
        subprocess.run([str(javac), "-cp", str(jar), "Bridge.java"], cwd=tmp, check=True)
        for name, image in test_images().items():
            arrays[f"{name}/input"] = image
            tifffile.imwrite(tmp / "in.tif", image, photometric="minisblack")
            for k, (radius, light, smooth, corners) in enumerate(SETTINGS):
                flags = [str(v).lower() for v in (light, smooth, corners)]
                subprocess.run([str(java), "-Djava.awt.headless=true", "-cp", os.pathsep.join((str(jar), str(tmp))),
                                "Bridge", "in", str(radius), *flags], cwd=tmp, check=True)
                arrays[f"{name}/{k}/background"] = tifffile.imread(tmp / "in-bg.tif")
                arrays[f"{name}/{k}/corrected"] = tifffile.imread(tmp / "in-cor.tif")
    arrays["settings"] = np.array(SETTINGS, dtype=np.float64)
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **arrays)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.environ["FIJI_DIR"])
