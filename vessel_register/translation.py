"""Rotate the moving image, find translations by phase correlation and place it on the reference.

Coordinates use (row, column) arrays. A shift (dx, dy) moves the rotated
image right by dx and down by dy in reference pixels.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy import fft, ndimage as ndi

__all__ = ["RotatedImage", "TranslationPeak", "overlap_count", "overlap_samples", "overlap_slices", "periodic_shifts",
           "phase_correlation", "place_on_reference", "rotate_image", "signed_lag", "translation_peaks",
           "unit_spectrum"]


class RotatedImage(NamedTuple):
    """A fully kept rotated image.

    ``mask`` marks output pixels with source data. None means every pixel is valid.
    ``origin`` is the (y, x) position of ``values[0, 0]`` in the unrotated frame.
    """

    values: np.ndarray
    mask: np.ndarray | None
    origin: tuple[int, int]


class TranslationPeak(NamedTuple):
    rank: int
    x: int
    y: int
    response: float


def rotate_image(image, angle_deg) -> RotatedImage:
    """Rotate counterclockwise about the image center with bilinear sampling.

    The output keeps the whole rotated image, so its corners stay available.
    Multiples of 90 degrees use exact sample positions.
    """
    h, w = image.shape
    if angle_deg == 0:
        return RotatedImage(image, None, (0, 0))
    if angle_deg % 90 == 0 and h == w:
        return RotatedImage(np.rot90(image, int(angle_deg // 90) % 4), None, (0, 0))
    if angle_deg % 90 == 0:
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][int(angle_deg // 90) % 4]
    else:
        c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    rotation = np.array([[c, -s], [s, c]])  # (row, column) order
    center = (np.array(image.shape) - 1) / 2
    corners = np.array([[0, 0], [0, w - 1], [h - 1, 0], [h - 1, w - 1]])
    rotated_corners = (corners - center) @ rotation.T + center
    base = np.floor(rotated_corners.min(axis=0)).astype(int)
    last = np.ceil(rotated_corners.max(axis=0)).astype(int)
    inverse = rotation.T
    sampling = dict(matrix=inverse, offset=center + inverse @ (base - center),
                    output_shape=tuple(last - base + 1), order=1, mode="constant", cval=0, prefilter=False)
    values = ndi.affine_transform(image, output=np.float64, **sampling)
    mask = ndi.affine_transform(np.ones(image.shape, np.uint8), **sampling).astype(bool)
    return RotatedImage(values, mask, tuple(int(v) for v in base))


def overlap_slices(reference_shape, rotated_shape, origin, dx, dy):
    """Return (reference slices, rotated slices) where the two rectangles meet, or None."""
    top, left = origin[0] + dy, origin[1] + dx
    y0, x0 = max(0, top), max(0, left)
    y1 = min(reference_shape[0], top + rotated_shape[0])
    x1 = min(reference_shape[1], left + rotated_shape[1])
    if y0 >= y1 or x0 >= x1:
        return None
    return (slice(y0, y1), slice(x0, x1)), (slice(y0 - top, y1 - top), slice(x0 - left, x1 - left))


def place_on_reference(field: RotatedImage, shape, dx=0, dy=0, *, validity=False) -> np.ndarray:
    """Place intensities, or valid coverage when ``validity`` is true, on the reference frame."""
    values, mask, origin = field
    canvas = np.zeros(shape, dtype=bool if validity else values.dtype)
    region = overlap_slices(shape, values.shape, origin, dx, dy)
    if region is not None:
        dst, src = region
        if validity:
            canvas[dst] = True if mask is None else mask[src]
        else:
            canvas[dst] = values[src]
    return canvas


def overlap_samples(reference, field: RotatedImage, dx, dy):
    """Return paired reference and moving samples inside the moving footprint."""
    values, mask, origin = field
    region = overlap_slices(reference.shape, values.shape, origin, dx, dy)
    if region is None:
        return reference[:0, :0], values[:0, :0]
    dst, src = region
    a, b = reference[dst], values[src]
    if mask is None:
        return a, b
    valid = mask[src]
    return a[valid], b[valid]


def overlap_count(reference_shape, field: RotatedImage, dx, dy) -> int:
    """Count reference pixels covered by valid moving data."""
    values, mask, origin = field
    region = overlap_slices(reference_shape, values.shape, origin, dx, dy)
    if region is None:
        return 0
    dst, src = region
    if mask is None:
        return (dst[0].stop - dst[0].start) * (dst[1].stop - dst[1].start)
    return int(np.count_nonzero(mask[src]))


def unit_spectrum(image) -> np.ndarray:
    """Return the real-input FFT with each coefficient scaled to unit magnitude."""
    F = fft.rfft2(np.asarray(image, dtype=np.float64))
    strength = np.abs(F)
    return np.divide(F, strength, out=np.zeros_like(F), where=strength > 0)


def phase_correlation(reference_spectrum, field: RotatedImage, shape) -> np.ndarray:
    """Return the translation phase-correlation map for one rotated moving image."""
    moving_canvas = place_on_reference(field, shape)
    product = reference_spectrum * np.conj(unit_spectrum(moving_canvas))
    return fft.irfft2(product, s=shape)


def signed_lag(index, period) -> int:
    return int((index + period // 2) % period - period // 2)


def translation_peaks(response, max_peaks=3, exclusion_radius=8) -> list[TranslationPeak]:
    """Return up to ``max_peaks`` periodic local maxima, suppressing a disk around each one."""
    h, w = response.shape
    peaks: list[TranslationPeak] = []
    if np.ptp(response) == 0:
        return peaks
    local = response == ndi.maximum_filter(response, size=3, mode="wrap")
    available = np.where(local, response, -np.inf)
    r = int(exclusion_radius)
    yi, xi = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xi**2 + yi**2 <= r**2
    for rank in range(1, max_peaks + 1):
        y, x = np.unravel_index(available.argmax(), available.shape)
        if not np.isfinite(available[y, x]):
            break
        peaks.append(TranslationPeak(rank, signed_lag(x, w), signed_lag(y, h), float(response[y, x])))
        available[(y + yi[disk]) % h, (x + xi[disk]) % w] = -np.inf
    return peaks


def periodic_shifts(field: RotatedImage, shape, px, py) -> list[tuple[int, int]]:
    """List every shift (px + kW, py + mH) whose rectangle can touch the reference."""
    values, _, (by, bx) = field
    h, w = shape
    rh, rw = values.shape

    # Rectangle contact requires -(origin + size - 1) <= shift <= frame_size - 1 - origin.
    def shifts(p, period, first, last):
        lo = math.ceil((first - p) / period)
        hi = math.floor((last - p) / period)
        return [p + k * period for k in range(lo, hi + 1)]

    xs = shifts(px, w, -(bx + rw - 1), w - 1 - bx)
    ys = shifts(py, h, -(by + rh - 1), h - 1 - by)
    return [(dx, dy) for dx in xs for dy in ys]
