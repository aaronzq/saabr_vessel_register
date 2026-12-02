"""Read and write single-plane grayscale TIFFs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile

__all__ = ["SUPPORTED_DTYPES", "read_plane", "write_plane"]

SUPPORTED_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32))


def read_plane(path) -> np.ndarray:
    """Return the only 2D plane of a grayscale TIFF in native byte order."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    with tifffile.TiffFile(path) as tif:
        if len(tif.pages) != 1 or len(tif.pages[0].shape) != 2:
            raise ValueError(f"{path.name} must contain one 2D grayscale image.")
        image = tif.pages[0].asarray()
    native = image.dtype.newbyteorder("=")
    if native not in SUPPORTED_DTYPES:
        raise ValueError(f"{path.name} has dtype {image.dtype}. Use uint8, uint16 or float32 grayscale.")
    if not np.isfinite(image).all():
        raise ValueError(f"{path.name} contains a non-finite intensity.")
    return image.astype(native, copy=False)


def write_plane(path, image) -> None:
    """Write one grayscale plane as a TIFF."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, np.asarray(image), photometric="minisblack")
