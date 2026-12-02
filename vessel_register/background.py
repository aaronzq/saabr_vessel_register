"""Sliding-paraboloid background subtraction without Fiji.

This module ports the "sliding paraboloid" mode of ImageJ 1.54p
``ij.plugin.filter.BackgroundSubtracter.rollingBallBackground``. It keeps the
Java float32 arithmetic, the operation order and the integer conversions, so
the outputs match ImageJ pixel for pixel.

ImageJ 1 is in the public domain. The original Java code is by Michael Schmid
and Wayne Rasband: https://github.com/imagej/ImageJ (tag v1.54p).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import os
from typing import NamedTuple

import numba
import numpy as np

__all__ = ["BackgroundResult", "sliding_paraboloid", "subtract_background"]

_f32 = np.float32
_FLOAT_MAX = np.float32(np.finfo(np.float32).max)
_THIRD = np.float32(0.33333333)
_LINE_END = np.int64(2**31 - 1)  # Java Integer.MAX_VALUE stops the search loop.
_INT_MIN, _INT_LIMIT = -(2.0**31), 2.0**31

_jit = numba.njit(cache=True, error_model="numpy", fastmath=False)


@_jit
def _filter3(pixels, length, pixel0, inc, maximum):
    """Apply a 3-point maximum or mean along one line. Return the summed change."""
    shift = 0.0
    v3 = pixels[pixel0]
    v2 = v3
    p = pixel0
    for i in range(length):
        v1 = v2
        v2 = v3
        if i < length - 1:
            v3 = pixels[p + inc]
        if maximum:
            top = v1 if v1 > v3 else v3
            if v2 > top:
                top = v2
            shift += np.float64(top - v2)
            pixels[p] = top
        else:
            pixels[p] = (v1 + v2 + v3) * _THIRD
        p += inc
    return shift


@_jit
def _filter3x3(pixels, width, height, maximum):
    shift = 0.0
    for y in range(height):
        shift += _filter3(pixels, width, y * width, 1, maximum)
    for x in range(width):
        shift += _filter3(pixels, height, x, width, maximum)
    return shift / width / height


@_jit
def _line_slide_parabola(pixels, start, inc, length, coeff2, cache, next_point,
                         edges, want_edges):
    """Slide a parabola under one line and fill the points it cannot touch.

    When ``want_edges`` is true, write the two edge values corrected for edge
    particles into ``edges``.
    """
    min_value = _FLOAT_MAX
    last_point = 0
    first_corner = length - 1
    last_corner = 0
    v_previous1 = _f32(0.0)
    v_previous2 = _f32(0.0)
    curvature_test = _f32(1.999) * coeff2
    p = start
    for i in range(length):
        v = pixels[p]
        cache[i] = v
        if v < min_value:
            min_value = v
        if i >= 2 and v_previous1 + v_previous1 - v_previous2 - v < curvature_test:
            next_point[last_point] = i - 1
            last_point = i - 1
        v_previous2 = v_previous1
        v_previous1 = v
        p += inc
    next_point[last_point] = length - 1
    next_point[length - 1] = _LINE_END

    i1 = 0
    while i1 < length - 1:
        v1 = cache[i1]
        min_slope = _FLOAT_MAX
        i2 = 0
        search_to = length
        recalculate = 0
        j = next_point[i1]
        while j < search_to:
            v2 = cache[j]
            step = _f32(j - i1)
            slope = (v2 - v1) / step + coeff2 * step
            if slope < min_slope:
                min_slope = slope
                i2 = j
                recalculate = -3
            if recalculate == 0:
                b = np.float64(_f32(0.5) * min_slope / coeff2)
                reach = b + math.sqrt(b * b + np.float64((v1 - min_value) / coeff2)) + 1.0
                # Java (int) casts truncate, map NaN to 0 and saturate. Saturated
                # values make maxSearch negative or too large, so they never apply.
                if reach != reach:
                    reach = 0.0
                if _INT_MIN < reach < _INT_LIMIT:
                    max_search = i1 + int(reach)
                    if 0 < max_search < search_to:
                        search_to = max_search
            j = next_point[j]
            recalculate += 1
        if i1 == 0:
            first_corner = i2
        if i2 == length - 1:
            last_corner = i1
        p = start + (i1 + 1) * inc
        for j in range(i1 + 1, i2):
            step = _f32(j - i1)
            pixels[p] = v1 + step * (min_slope - step * coeff2)
            p += inc
        i1 = i2

    if want_edges:
        if 4 * first_corner >= length:
            first_corner = 0
        if 4 * (length - 1 - last_corner) >= length:
            last_corner = length - 1
        v1 = cache[first_corner]
        v2 = cache[last_corner]
        span = _f32(last_corner - first_corner)
        slope = (v2 - v1) / span
        value0 = v1 - slope * _f32(first_corner)
        coeff6 = _f32(0.0)
        mid = _f32(0.5) * _f32(last_corner + first_corner)
        for i in range((length + 2) // 3, (2 * length) // 3 + 1):
            dx = (_f32(i) - mid) * _f32(2.0) / span
            poly6 = dx * dx * dx * dx * dx * dx - _f32(1.0)
            if cache[i] < value0 + slope * _f32(i) + coeff6 * poly6:
                coeff6 = -(value0 + slope * _f32(i) - cache[i]) / poly6
        dx = (_f32(first_corner) - mid) * _f32(2.0) / span
        edges[0] = (value0 + coeff6 * (dx * dx * dx * dx * dx * dx - _f32(1.0))
                    + coeff2 * _f32(first_corner) * _f32(first_corner))
        dx = (_f32(last_corner) - mid) * _f32(2.0) / span
        tail = _f32(length - 1 - last_corner)
        edges[1] = (value0 + _f32(length - 1) * slope
                    + coeff6 * (dx * dx * dx * dx * dx * dx - _f32(1.0))
                    + coeff2 * tail * tail)


@_jit
def _correct_corners(pixels, width, height, coeff2, cache, next_point):
    """Lower corner pixels that sit on a particle, as ImageJ does."""
    corners = np.zeros(4, np.float32)
    edges = np.zeros(2, np.float32)
    _line_slide_parabola(pixels, 0, 1, width, coeff2, cache, next_point, edges, True)
    corners[0] = edges[0]
    corners[1] = edges[1]
    _line_slide_parabola(pixels, (height - 1) * width, 1, width, coeff2, cache, next_point, edges, True)
    corners[2] = edges[0]
    corners[3] = edges[1]
    _line_slide_parabola(pixels, 0, width, height, coeff2, cache, next_point, edges, True)
    corners[0] += edges[0]
    corners[2] += edges[1]
    _line_slide_parabola(pixels, width - 1, width, height, coeff2, cache, next_point, edges, True)
    corners[1] += edges[0]
    corners[3] += edges[1]
    diag = min(width, height)
    coeff2diag = _f32(2.0) * coeff2
    _line_slide_parabola(pixels, 0, 1 + width, diag, coeff2diag, cache, next_point, edges, True)
    corners[0] += edges[0]
    _line_slide_parabola(pixels, width - 1, width - 1, diag, coeff2diag, cache, next_point, edges, True)
    corners[1] += edges[0]
    _line_slide_parabola(pixels, (height - 1) * width, 1 - width, diag, coeff2diag, cache, next_point,
                         edges, True)
    corners[2] += edges[0]
    _line_slide_parabola(pixels, width * height - 1, -1 - width, diag, coeff2diag, cache, next_point,
                         edges, True)
    corners[3] += edges[0]
    three = _f32(3.0)
    for index, corner in ((0, 0), (width - 1, 1), ((height - 1) * width, 2), (width * height - 1, 3)):
        if pixels[index] > corners[corner] / three:
            pixels[index] = corners[corner] / three


def _worker_count(workers):
    if isinstance(workers, (bool, np.bool_)) or not isinstance(workers, (int, np.integer)) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    return min(int(workers), os.cpu_count() or 1)


@numba.njit(nogil=True, cache=True, error_model="numpy", fastmath=False)
def _sweep_lines(pixels, starts, lengths, stride, curvature, cache, successors):
    edges = np.empty(2, np.float32)
    for i in range(len(starts)):
        _line_slide_parabola(pixels, starts[i], stride, lengths[i], curvature,
                             cache, successors, edges, False)


def _paraboloid_background(pixels, width, height, radius, invert, presmooth, correct, workers):
    """Finish each directional sweep before the next sweep reads its pixels."""
    rows, cols = np.arange(height), np.arange(width)
    families = (
        (rows * width, np.full(height, width), 1),
        (cols, np.full(width, height), width),
        (cols[:-2], np.minimum(height, width - cols[:-2]), width + 1),
        (rows[1:-2] * width, np.minimum(width, height - rows[1:-2]), width + 1),
        (cols[2:], np.minimum(height, cols[2:] + 1), width - 1),
        (rows[:-2] * width + width - 1, np.minimum(width, height - rows[:-2]), width - 1),
    )
    size = max(width, height)
    workers = min(workers, size)
    cache = np.empty((workers, size), np.float32)
    successors = np.empty((workers, size), np.int64)
    axial, diagonal = _f32(0.5) / radius, _f32(1.0) / radius
    shift = _f32(0)
    if invert:
        np.negative(pixels, out=pixels)
    if presmooth:
        shift = _f32(_filter3x3(pixels, width, height, True))
        _filter3x3(pixels, width, height, False)
    if correct:
        _correct_corners(pixels, width, height, axial, cache[0], successors[0])

    with (ThreadPoolExecutor(workers) if workers > 1 else nullcontext()) as pool:
        for direction in (0, 1, 0, 2, 3, 4, 5, 2, 3):
            starts, lengths, stride = families[direction]
            curvature = axial if direction < 2 else diagonal
            if pool is None:
                _sweep_lines(pixels, starts, lengths, stride, curvature, cache[0], successors[0])
                continue
            futures = []
            chunk = max(1, (len(starts) + workers - 1) // workers)
            for worker, first in enumerate(range(0, len(starts), chunk)):
                section = slice(first, first + chunk)
                futures.append(pool.submit(_sweep_lines, pixels, starts[section], lengths[section],
                                           stride, curvature, cache[worker], successors[worker]))
            for future in futures:
                future.result()
    if presmooth:
        pixels -= shift
    if invert:
        np.negative(pixels, out=pixels)


class BackgroundResult(NamedTuple):
    """Estimated background and corrected image, both in the input pixel type."""

    background: np.ndarray
    corrected: np.ndarray


_INTEGER_TOP = {np.dtype(np.uint8): 255.0, np.dtype(np.uint16): 65535.0}


def _to_input_type(values, dtype):
    """Clip and truncate float32 values like ImageJ's (byte) and (short) casts."""
    if dtype == np.float32:
        return values
    top = np.float32(_INTEGER_TOP[dtype])
    return np.clip(values, np.float32(0), top).astype(dtype)


def sliding_paraboloid(image, radius=32.0, *, light_background=False, presmooth=True,
                       correct_corners=True, workers=1):
    """Estimate and subtract the background with ImageJ's sliding paraboloid.

    Parameters
    ----------
    image : 2D array of uint8, uint16 or float32
        One grayscale plane.
    radius : float
        Curvature radius of the paraboloid in pixels (ImageJ "rolling ball radius").
    light_background : bool
        Set true for dark objects on a bright field.
    presmooth : bool
        Apply ImageJ's 3x3 maximum and 3x3 mean before the fit.
    correct_corners : bool
        Detect particles in the image corners so they stay out of the background.

    workers : int
        Maximum threads for independent lines in each sweep. One uses serial execution.

    Returns
    -------
    BackgroundResult
        ``background`` matches ImageJ with "Create background" on.
        ``corrected`` matches ImageJ with it off. Both keep the input pixel type.
    """
    image = np.asarray(image)
    if image.ndim != 2:
        raise ValueError("Background subtraction needs one 2D grayscale image.")
    dtype = image.dtype.newbyteorder("=")
    if dtype not in (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.float32)):
        raise ValueError(f"Unsupported pixel type {image.dtype}. Use uint8, uint16 or float32.")
    height, width = image.shape
    if height < 3 or width < 3:
        raise ValueError("Background subtraction needs an image of at least 3 x 3 pixels.")
    if not radius > 0:
        raise ValueError("The radius must be positive.")

    original = np.ascontiguousarray(image, dtype=np.float32)
    pixels = original.ravel().copy()
    _paraboloid_background(pixels, width, height, np.float32(radius), bool(light_background),
                           bool(presmooth), bool(correct_corners), _worker_count(workers))
    background = pixels.reshape(height, width)

    if dtype == np.float32:
        return BackgroundResult(background, original - background)
    # ImageJ adds 0.5 to round, or the full range plus 0.5 for a light background.
    offset = np.float32(_INTEGER_TOP[dtype] + 0.5 if light_background else 0.5)
    stored_background = _to_input_type(background + np.float32(0.5), dtype)
    corrected = _to_input_type(original - background + offset, dtype)
    return BackgroundResult(stored_background, corrected)


def subtract_background(image, radius=32.0, **options):
    """Return only the corrected image. See :func:`sliding_paraboloid`."""
    return sliding_paraboloid(image, radius, **options).corrected
