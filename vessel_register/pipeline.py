"""Register a moving image onto a reference with rotation and integer translation.

Steps:

1. Subtract the background from both images (ImageJ sliding paraboloid).
2. Propose rotation angles from polar Fourier magnitudes.
3. For each angle, rotate the moving image and find translation peaks by phase correlation.
4. Expand each peak into all periodic shifts that touch the reference.
5. Score shifts with enough overlap by Pearson correlation and keep the best.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from .background import sliding_paraboloid
from .io import SUPPORTED_DTYPES, read_plane
from .rotation import (AngleCandidate, angular_phase_curve, candidate_angles, centered_magnitude,
                       max_ring_radius, polar_magnitudes)
from .translation import (RotatedImage, overlap_count, overlap_samples, periodic_shifts, phase_correlation,
                          place_on_reference, rotate_image, translation_peaks, unit_spectrum)

__all__ = ["Candidate", "RegistrationResult", "RegistrationSettings", "register", "register_files",
           "signed_pearson", "warp_to_reference"]


@dataclass(frozen=True)
class RegistrationSettings:
    """Tunable parameters. The defaults reproduce the walkthrough notebook."""

    background_radius: float = 32.0
    light_background: bool = False
    presmooth: bool = True
    correct_corners: bool = True
    subtract_background: bool = True
    n_angles: int = 1800                  # samples over a half-turn: 0.1 degree steps
    max_angle_peaks: int = 3
    max_shift_peaks: int = 3
    peak_exclusion_px: int = 8
    min_overlap_fraction: float = 0.10    # of the reference area, tested exactly

    def __post_init__(self):
        if self.n_angles < 2:
            raise ValueError("n_angles must be at least 2.")
        if not 0 <= self.min_overlap_fraction <= 1:
            raise ValueError("min_overlap_fraction must be between 0 and 1.")


@dataclass(frozen=True)
class Candidate:
    """One physical alignment: rotate by ``angle_deg``, then shift by (dx, dy) pixels."""

    angle_deg: float
    dx: int
    dy: int
    angle_peak: int        # 0 marks the 0 degree control
    half_turn_deg: int
    shift_peak: int
    overlap_pixels: int
    overlap_fraction: float
    pearson_r: float | None
    passes_overlap: bool

    @property
    def eligible(self) -> bool:
        return self.passes_overlap and self.pearson_r is not None


@dataclass
class RegistrationResult:
    """Best alignment and every scored candidate, best first."""

    best: Candidate | None
    candidates: list[Candidate]
    angle_candidates: list[AngleCandidate]
    settings: RegistrationSettings
    reference_shape: tuple[int, int]
    corrected_reference: np.ndarray | None = field(default=None, repr=False)
    corrected_moving: np.ndarray | None = field(default=None, repr=False)

    @property
    def success(self) -> bool:
        return self.best is not None

    def summary(self) -> dict:
        """Return the winning transform as plain values, or None values on failure."""
        best = self.best
        return {
            "angle_deg": best and best.angle_deg,
            "dx_px": best and best.dx,
            "dy_px": best and best.dy,
            "pearson_r": best and best.pearson_r,
            "overlap_pct": best and 100 * best.overlap_fraction,
            "candidates": len(self.candidates),
            "eligible": sum(c.eligible for c in self.candidates),
        }

    def to_dict(self) -> dict:
        return {"summary": self.summary(), "settings": asdict(self.settings),
                "candidates": [asdict(c) for c in self.candidates],
                "angle_candidates": [asdict(a) for a in self.angle_candidates]}


def signed_pearson(a, b) -> float | None:
    """Pearson correlation of paired samples. None for fewer than 2 pairs or zero variance."""
    if a.size < 2:
        return None
    ac = a.astype(np.float64, copy=True).ravel()
    bc = b.astype(np.float64, copy=True).ravel()
    ac -= ac.mean()
    bc -= bc.mean()
    aa = np.einsum("i,i->", ac, ac)
    bb = np.einsum("i,i->", bc, bc)
    if aa == 0 or bb == 0:
        return None
    return float(np.clip(np.einsum("i,i->", ac, bc) / math.sqrt(aa * bb), -1, 1))


def _rank_key(c: Candidate):
    # Best Pearson first. Ties: more overlap, smaller rotation, better translation peak.
    r = c.pearson_r
    return (c.eligible, r if r is not None else -math.inf, c.overlap_pixels, -abs(c.angle_deg), -c.shift_peak)


def _check_image(image, name):
    if image.ndim != 2:
        raise ValueError(f"The {name} image must be 2D.")
    if image.dtype.newbyteorder("=") not in SUPPORTED_DTYPES:
        raise ValueError(f"The {name} image has dtype {image.dtype}. Use uint8, uint16 or float32.")
    if not np.isfinite(image).all():
        raise ValueError(f"The {name} image contains a non-finite intensity.")
    if max_ring_radius(image.shape) < 1:
        raise ValueError("These image dimensions are too small to sample a full frequency ring.")


def _check_pair(reference, moving):
    _check_image(reference, "reference")
    _check_image(moving, "moving")
    if reference.shape != moving.shape:
        raise ValueError(f"Image dimensions must match. Found {reference.shape} and {moving.shape}.")


def _prepare_image(image, settings, workers):
    if not settings.subtract_background:
        return image
    return sliding_paraboloid(image, settings.background_radius,
                              light_background=settings.light_background, presmooth=settings.presmooth,
                              correct_corners=settings.correct_corners, workers=workers).corrected


def score_candidates(ref, mov, angles: list[AngleCandidate], settings: RegistrationSettings) -> list[Candidate]:
    """Score every angle, translation peak and periodic shift. Return them best first."""
    limit = Fraction(str(settings.min_overlap_fraction))
    reference_spectrum = unit_spectrum(ref)
    rows = []
    for option in sorted(angles, key=lambda a: (abs(a.angle_deg), a.angle_deg)):
        field_ = rotate_image(mov, option.angle_deg)
        response = phase_correlation(reference_spectrum, field_, ref.shape)
        for peak in translation_peaks(response, settings.max_shift_peaks, settings.peak_exclusion_px):
            for dx, dy in periodic_shifts(field_, ref.shape, peak.x, peak.y):
                n = overlap_count(ref.shape, field_, dx, dy)
                if n == 0:
                    continue
                passes = n * limit.denominator >= limit.numerator * ref.size
                r = signed_pearson(*overlap_samples(ref, field_, dx, dy)) if passes else None
                rows.append(Candidate(option.angle_deg, dx, dy, option.peak_rank, option.half_turn_deg,
                                      peak.rank, n, n / ref.size, r, passes))
    return sorted(rows, key=_rank_key, reverse=True)


def register(reference, moving, settings: RegistrationSettings | None = None, *,
             keep_corrected=False, background_workers=1) -> RegistrationResult:
    """Find the rotation and shift that map ``moving`` onto ``reference``.

    Both inputs are 2D uint8, uint16 or float32 arrays of the same shape.
    Positive angles rotate the moving image counterclockwise as displayed.
    Positive dx moves it right and positive dy moves it down.
    """
    settings = settings or RegistrationSettings()
    reference, moving = np.asarray(reference), np.asarray(moving)
    _check_pair(reference, moving)

    ref = _prepare_image(reference, settings, background_workers)
    mov = _prepare_image(moving, settings, background_workers)
    return _register_corrected(ref, mov, settings, keep_corrected=keep_corrected)


def _register_corrected(ref, mov, settings, *, keep_corrected=False):
    """Run the phase search on already prepared planes."""
    polar_ref = polar_magnitudes(centered_magnitude(ref), settings.n_angles)
    polar_mov = polar_magnitudes(centered_magnitude(mov), settings.n_angles)
    angles = candidate_angles(angular_phase_curve(polar_ref, polar_mov), settings.max_angle_peaks)
    del polar_ref, polar_mov

    ranked = score_candidates(ref, mov, angles, settings)
    best = next((c for c in ranked if c.eligible), None)
    return RegistrationResult(best, ranked, angles, settings, ref.shape,
                              ref if keep_corrected else None, mov if keep_corrected else None)


def register_files(reference_path, moving_path, settings: RegistrationSettings | None = None,
                   **kwargs) -> RegistrationResult:
    """Read two single-plane TIFFs and register them. See :func:`register`."""
    return register(read_plane(Path(reference_path)), read_plane(Path(moving_path)), settings, **kwargs)


def warp_to_reference(moving, angle_deg, dx, dy, shape):
    """Return the moving image resampled into the reference frame and its validity mask.

    Pixels without moving data are zero and False in the mask.
    """
    rotated: RotatedImage = rotate_image(np.asarray(moving), angle_deg)
    return (place_on_reference(rotated, shape, dx, dy),
            place_on_reference(rotated, shape, dx, dy, validity=True))
