"""Application API for repeated rigid registration against one reference."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .background import _worker_count
from .pipeline import (RegistrationResult, RegistrationSettings, _check_image, _prepare_image,
                       _register_corrected, signed_pearson, warp_to_reference)
from .sift import Features, RigidTransform, SiftRegistration, detect_features, fit_rigid, match_features


@dataclass(frozen=True)
class AlignmentResult:
    """The selected transform and evidence from the SIFT attempt and optional phase search."""

    transform: RigidTransform | None
    method: str | None
    overlap_fraction: float | None
    pearson_r: float | None
    sift: SiftRegistration = field(repr=False)
    fallback_reason: str | None = None
    phase: RegistrationResult | None = field(default=None, repr=False)

    @property
    def success(self):
        return self.transform is not None

    @property
    def sift_inliers(self):
        return int(self.sift.inliers.sum())

    @property
    def inlier_rms_px(self):
        """RMS for the selected SIFT transform, in reference pixels."""
        return self.sift.inlier_rms_px if self.method == "sift" else None

    def summary(self):
        pose = self.transform
        return {
            "method": self.method,
            "angle_deg": pose.angle_deg if pose else None,
            "dx_px": pose.dx if pose else None,
            "dy_px": pose.dy if pose else None,
            "overlap_pct": 100 * self.overlap_fraction if self.overlap_fraction is not None else None,
            "pearson_r": self.pearson_r,
            "sift_matches": len(self.sift.inliers),
            "sift_inliers": self.sift_inliers,
            "inlier_rms_px": self.inlier_rms_px,
            "fallback_reason": self.fallback_reason,
            "candidates": len(self.phase.candidates) if self.phase else None,
            "eligible": sum(c.eligible for c in self.phase.candidates) if self.phase else None,
        }


class VesselRegistrar:
    """Cache a reference and register moving images using SIFT with a phase fallback."""

    def __init__(self, reference=None, *, min_sift_inliers=4, background_workers=1,
                 settings: RegistrationSettings | None = None):
        if (isinstance(min_sift_inliers, (bool, np.bool_))
                or not isinstance(min_sift_inliers, (int, np.integer)) or min_sift_inliers < 3):
            raise ValueError("min_sift_inliers must be an integer of at least 3.")
        self._min_sift_inliers = int(min_sift_inliers)
        self._workers = _worker_count(background_workers)
        self._settings = settings or RegistrationSettings()
        self._reference: tuple[np.ndarray, Features] | None = None
        if reference is not None:
            self.set_reference(reference)

    def set_reference(self, reference):
        """Prepare a replacement reference. Publish it only after all steps succeed."""
        image = np.asarray(reference)
        _check_image(image, "reference")
        fixed = _prepare_image(image, self._settings, self._workers)
        if fixed is image:
            fixed = image.copy()
        self._reference = fixed, detect_features(fixed)

    def register(self, moving) -> AlignmentResult:
        """Map a moving plane into the reference frame and score its valid overlap."""
        reference = self._reference
        if reference is None:
            raise RuntimeError("Set a reference before registering a moving image.")
        fixed, features = reference
        image = np.asarray(moving)
        _check_image(image, "moving")
        if image.shape != fixed.shape:
            raise ValueError(f"Image dimensions must match. Found {fixed.shape} and {image.shape}.")
        corrected = _prepare_image(image, self._settings, self._workers)
        src, dst = match_features(detect_features(corrected), features)
        sift = fit_rigid(src, dst, fixed.shape)
        count = int(sift.inliers.sum())
        pose = sift.transform
        if pose is not None and count >= self._min_sift_inliers:
            aligned, valid = warp_to_reference(corrected, pose.angle_deg, pose.dx, pose.dy, fixed.shape)
            score = signed_pearson(fixed[valid], aligned[valid])
            return AlignmentResult(pose, "sift", float(valid.mean()), score, sift)

        reason = f"SIFT found {count} supporting pairs. Minimum required: {self._min_sift_inliers}."
        phase = _register_corrected(fixed, corrected, self._settings)
        best = phase.best
        if best is None:
            return AlignmentResult(None, None, None, None, sift, reason, phase)
        pose = RigidTransform(best.angle_deg, best.dx, best.dy)
        return AlignmentResult(pose, "phase", best.overlap_fraction, best.pearson_r, sift, reason, phase)
