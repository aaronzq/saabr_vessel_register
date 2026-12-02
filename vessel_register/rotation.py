"""Propose rotation angles from the polar Fourier magnitudes of two images.

Translation changes only the Fourier phase, so the magnitudes depend on the
rotation alone. Phase correlation along angle on polar rings gives candidate
rotations. Each angular peak gives two physical angles, alpha and alpha+180.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage as ndi, signal

__all__ = ["AngleCandidate", "angular_phase_curve", "candidate_angles", "centered_magnitude",
           "max_ring_radius", "polar_magnitudes", "rotation_peak_bins", "signed_angle"]


@dataclass(frozen=True)
class AngleCandidate:
    """One physical rotation to test.

    ``peak_rank`` is 0 for the added 0 degree control. ``response`` is None for it.
    """

    angle_deg: float
    peak_rank: int
    response: float | None
    half_turn_deg: int


def signed_angle(degrees) -> float:
    """Wrap an angle into [-180, 180) degrees."""
    return round((float(degrees) + 180.0) % 360.0 - 180.0, 6)


def centered_magnitude(image) -> np.ndarray:
    """Return |FFT| with zero frequency at the center and the DC sample set to zero."""
    transform = fft.fft2(np.asarray(image).astype(np.float64, copy=False))
    magnitude = fft.fftshift(np.abs(transform))
    center = tuple(length // 2 for length in magnitude.shape)
    magnitude[center] = 0.0
    return magnitude


def max_ring_radius(shape) -> int:
    """Return the largest ring index that stays inside the Fourier grid."""
    short_side = min(shape)
    return min(((size - 1) // 2) * short_side // size for size in shape)


def polar_magnitudes(magnitude, n_angles=1800) -> np.ndarray:
    """Sample a centered magnitude on half-rings, one row per radius index.

    Columns follow angle counterclockwise from the right, from 0 to 180 degrees.
    Radius index j stands for j / min(H, W) cycles per pixel.
    """
    height, width = magnitude.shape
    cy, cx = height // 2, width // 2
    short_side = min(height, width)
    max_radius = max_ring_radius(magnitude.shape)
    if max_radius < 1:
        raise ValueError("This image pair is too small to contain a full Fourier ring.")
    rho = np.arange(1, max_radius + 1, dtype=float)[:, None] / short_side
    theta = np.arange(n_angles, dtype=float) * (np.pi / n_angles)
    # A positive display angle moves up in the image, so the row coordinate decreases.
    rows = cy - height * rho * np.sin(theta)
    cols = cx + width * rho * np.cos(theta)
    return ndi.map_coordinates(magnitude, np.stack((rows, cols)), order=1, mode="nearest", prefilter=False)


def angular_phase_curve(polar_ref, polar_mov) -> np.ndarray:
    """Return the angular phase-correlation response, summed over rings before normalization.

    Index i of the result is a rotation of i * 180 / n_angles degrees, periodic in 180 degrees.
    """
    n_angles = polar_ref.shape[1]
    angular_ref = fft.rfft(polar_ref, axis=1)
    angular_mov = fft.rfft(polar_mov, axis=1)
    cross = np.einsum("rk,rk->k", angular_ref, angular_mov.conj())
    cross[0] = 0
    strength = np.abs(cross)
    usable = strength > np.finfo(np.float64).eps * strength.max()
    phase_only = np.divide(cross, strength, out=np.zeros_like(cross), where=usable)
    return fft.irfft(phase_only, n=n_angles)


def rotation_peak_bins(curve, max_peaks=3, min_separation_bins=1) -> list[int]:
    """Return up to ``max_peaks`` local-maximum bins, highest first, on a periodic curve."""
    n = curve.size
    all_peaks, _ = signal.find_peaks(np.tile(curve, 3))
    bins = all_peaks[(all_peaks >= n) & (all_peaks < 2 * n)] - n
    selected = []
    for i in sorted(bins, key=lambda b: (-curve[b], b)):
        if all(min(abs(i - other), n - abs(i - other)) >= min_separation_bins for other in selected):
            selected.append(int(i))
            if len(selected) == max_peaks:
                break
    return selected


def candidate_angles(curve, max_peaks=3) -> list[AngleCandidate]:
    """Turn the angular curve into physical angles, plus a 0 degree control.

    A repeated physical angle keeps its first, highest-ranked entry.
    """
    n = curve.size
    options: dict[float, AngleCandidate] = {}
    for rank, i in enumerate(rotation_peak_bins(curve, max_peaks), 1):
        base_angle = ((i + n // 2) % n - n // 2) * 180.0 / n
        for flip in (0, 180):
            angle = signed_angle(base_angle + flip)
            options.setdefault(angle, AngleCandidate(angle, rank, float(curve[i]), flip))
    options.setdefault(0.0, AngleCandidate(0.0, 0, None, 0))
    return list(options.values())
