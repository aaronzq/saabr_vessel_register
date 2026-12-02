"""SIFT registration. Coordinates map the moving image to the reference."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .pipeline import _check_pair


@dataclass
class Features:
    image: np.ndarray
    xy: np.ndarray
    descriptors: np.ndarray | None


@dataclass(frozen=True)
class RigidTransform:
    angle_deg: float
    dx: int
    dy: int


@dataclass
class SiftRegistration:
    moving_xy: np.ndarray
    reference_xy: np.ndarray
    inliers: np.ndarray
    transform: RigidTransform | None
    inlier_rms_px: float | None = None


def detect_features(image):
    """Scale one grayscale plane to eight bits, then compute SIFT descriptors."""
    low, high = np.percentile(image, [1, 99.5])
    if high <= low:
        low, high = float(image.min()), float(image.max())
    preview = np.zeros(image.shape, np.uint8)
    if high > low:
        scaled = (image.astype(np.float64) - low) * (255.0 / (high - low))
        preview = np.clip(scaled, 0, 255).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=2500, enable_precise_upscale=False)
    points, descriptors = sift.detectAndCompute(preview, None)
    xy = np.array([p.pt for p in points], dtype=float).reshape(-1, 2)
    return Features(preview, xy, descriptors)


def match_features(moving, reference):
    """Apply Lowe's ratio test, then keep distinct locations on both images."""
    empty = np.empty((0, 2))
    if moving.descriptors is None or len(reference.xy) < 2:
        return empty.copy(), empty.copy()
    neighbors = cv2.BFMatcher(cv2.NORM_L2).knnMatch(moving.descriptors, reference.descriptors, k=2)
    ranked = []
    for best, runner in neighbors:
        if best.distance < 0.75 * runner.distance:
            ranked.append((best.distance / runner.distance, best.queryIdx, best.trainIdx))

    moving_seen, reference_seen = set(), set()
    pairs = []
    for _, i, j in sorted(ranked):
        src, dst = tuple(moving.xy[i]), tuple(reference.xy[j])
        if src not in moving_seen and dst not in reference_seen:
            pairs.append((i, j))
            moving_seen.add(src)
            reference_seen.add(dst)
    indices = np.asarray(pairs, dtype=int).reshape(-1, 2)
    return moving.xy[indices[:, 0]], reference.xy[indices[:, 1]]


def fit_rigid(moving_xy, reference_xy, shape):
    """Fit rotation and translation by two-point RANSAC, then refit the consensus."""
    count = len(moving_xy)
    empty = SiftRegistration(moving_xy, reference_xy, np.zeros(count, dtype=bool), None)
    if count < 3:
        return empty

    # A unit complex number rotates an (x, y) pair and preserves length.
    src = moving_xy[:, 0] + 1j * moving_xy[:, 1]
    dst = reference_xy[:, 0] + 1j * reference_xy[:, 1]
    if count * (count - 1) // 2 <= 1000:
        samples = combinations(range(count), 2)
    else:
        rng = np.random.default_rng(0)
        samples = (rng.choice(count, 2, replace=False) for _ in range(1000))

    best_mask = empty.inliers
    best_rank = (2, -np.inf)
    for i, j in samples:
        a, b = src[j] - src[i], dst[j] - dst[i]
        if min(abs(a), abs(b)) < 1:
            continue
        turn = (b / abs(b)) * (a / abs(a)).conjugate()
        offset = (dst[i] + dst[j] - turn * (src[i] + src[j])) / 2
        error = np.abs(turn * src + offset - dst)
        mask = error <= 3.0
        n = np.count_nonzero(mask)
        if n < 3:
            continue
        rank = (n, -np.mean(error[mask]**2))
        if rank > best_rank:
            best_rank, best_mask = rank, mask
            if n == count:
                break
    if best_rank[0] < 3:
        return empty

    src_mean, dst_mean = src[best_mask].mean(), dst[best_mask].mean()
    cross = np.vdot(src[best_mask] - src_mean, dst[best_mask] - dst_mean)
    if abs(cross) == 0:
        return empty
    turn = cross / abs(cross)
    offset = dst_mean - turn * src_mean

    # The package rotates around the center, then translates in whole pixels.
    center = complex((shape[1] - 1) / 2, (shape[0] - 1) / 2)
    shift = turn * center + offset - center
    dx, dy = round(shift.real), round(shift.imag)
    final_error = np.abs(turn * (src - center) + center + complex(dx, dy) - dst)
    inliers = final_error <= 3.0
    if np.count_nonzero(inliers) < 3:
        return empty
    angle = float((-np.angle(turn, deg=True) + 180) % 360 - 180)
    rms = float(np.sqrt(np.mean(final_error[inliers] ** 2)))
    return SiftRegistration(moving_xy, reference_xy, inliers, RigidTransform(angle, dx, dy), rms)


def register_sift(reference, moving):
    """Estimate a rigid transform independently of the phase-correlation pipeline."""
    reference, moving = np.asarray(reference), np.asarray(moving)
    _check_pair(reference, moving)
    ref_features = detect_features(reference)
    mov_features = detect_features(moving)
    src, dst = match_features(mov_features, ref_features)
    return fit_rigid(src, dst, reference.shape)
