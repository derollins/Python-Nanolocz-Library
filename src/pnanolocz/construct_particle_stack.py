"""
Particle-stack construction for AFM workflows.

This module ports MATLAB ``ConstructParticleStack.m`` from NanoLocz-lib 2025.

Given a full AFM image/movie and a table of particle localisations, it extracts
particle-centred crops, applies the per-particle rotation and sub-pixel
centring correction stored in the table, and returns a particle image stack.

Conventions
-----------
- ``image_target`` is a 2D image or frame-first ``(frames, rows, cols)`` stack.
- ``particle_images`` is a 2D image or particle-first
  ``(particles, rows, cols)`` stack; its spatial shape is the crop shape.
- Coordinates and frame numbers are 0-based, matching the detector table.
- A 2D ``particle_images`` is a template used for every particle; the result
  always has one crop per row of ``locs``.

Localisation table
------------------
``locs`` is a detector-style :class:`pandas.DataFrame` with one row per
particle and the columns:

    x      -> 0-based column coordinate
    y      -> 0-based row coordinate
    frame  -> 0-based frame index
 angle  -> rotation in degrees applied to the crop, positive = anticlockwise
              (as MATLAB ``imrotate``); optional, 0 when absent
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd  # type: ignore  # stubs optional; suppress import-untyped
from scipy.ndimage import rotate, shift

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.intp]]
Array = np.ndarray[Any, Any]


def _as_stack(image: Array, *, name: str = "image") -> FloatArray:
    """Return a 2D image or frame-first 3D stack as a 3D float64 stack."""
    arr = np.asarray(image, dtype=np.float64)

    if arr.ndim == 2:
        return arr[np.newaxis, :, :]

    if arr.ndim != 3:
        raise ValueError(f"{name} must be 2D or 3D, got shape {arr.shape}")

    return np.asarray(arr, dtype=np.float64)


def _matlab_round(value: float | Array) -> Array:
    """Round halves away from zero, like MATLAB ``round``."""
    arr = np.asarray(value, dtype=np.float64)
    return np.asarray(np.sign(arr) * np.floor(np.abs(arr) + 0.5), dtype=np.float64)


def _center_pad_or_crop(image: Array, target_shape: tuple[int, int]) -> FloatArray:
    """Center-pad or center-crop a 2D image to ``target_shape``."""
    src = np.asarray(image, dtype=np.float64)
    target_rows, target_cols = int(target_shape[0]), int(target_shape[1])

    out = np.zeros((target_rows, target_cols), dtype=np.float64)

    src_rows, src_cols = src.shape
    copy_rows = min(src_rows, target_rows)
    copy_cols = min(src_cols, target_cols)

    src_r0 = max(0, (src_rows - copy_rows) // 2)
    src_c0 = max(0, (src_cols - copy_cols) // 2)
    dst_r0 = max(0, (target_rows - copy_rows) // 2)
    dst_c0 = max(0, (target_cols - copy_cols) // 2)

    out[dst_r0 : dst_r0 + copy_rows, dst_c0 : dst_c0 + copy_cols] = src[
        src_r0 : src_r0 + copy_rows,
        src_c0 : src_c0 + copy_cols,
    ]
    return np.asarray(out, dtype=np.float64)


def _transform_particle_crop(
    crop: Array,
    angle_degrees: float,
    shift_y: float,
    shift_x: float,
    *,
    quick: bool,
) -> FloatArray:
    """Return the crop rotated by ``angle_degrees`` and shifted by the sub-pixel offset.

    A positive angle rotates anticlockwise on screen, as MATLAB ``imrotate``.
    Both branches rotate with cubic interpolation; the quick branch uses linear
    interpolation for the sub-pixel shift, as MATLAB ``imtranslate``.
    """
    arr = np.asarray(crop, dtype=np.float64)

    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    rotated = rotate(
        arr,
        angle=float(angle_degrees) if quick else -float(angle_degrees),
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )

    shifted = shift(
        rotated,
        shift=(float(shift_y), float(shift_x)),
        order=1 if quick else 3,
        mode="constant",
        cval=0.0,
        prefilter=not quick,
    )
    return np.asarray(shifted, dtype=np.float64)


def _construct_particle_stack(
    image_stack: FloatArray,
    particle_stack: FloatArray,
    x: FloatArray,
    y: FloatArray,
    frame: IntArray,
    angle: FloatArray,
    *,
    quick: bool,
    xtra: int,
) -> FloatArray:
    """Crop, rotate and centre every particle, returning a 3D stack."""
    n_frames = image_stack.shape[0]
    n_particles = particle_stack.shape[0]
    crop_rows, crop_cols = particle_stack.shape[1], particle_stack.shape[2]

    big_rows = crop_rows + 2 * xtra
    big_cols = crop_cols + 2 * xtra
    center_y = big_rows // 2
    center_x = big_cols // 2

    pad_y = center_y + 1
    pad_x = center_x + 1
    padded = np.pad(
        image_stack,
        ((0, 0), (pad_y, pad_y), (pad_x, pad_x)),
        mode="constant",
        constant_values=0.0,
    )

    result = np.zeros((n_particles, crop_rows, crop_cols), dtype=np.float64)

    for idx in range(n_particles):
        frame_idx = int(frame[idx])
        center_int_y = int(_matlab_round(y[idx]))
        center_int_x = int(_matlab_round(x[idx]))

        if 0 <= frame_idx < n_frames:
            start_y = center_int_y - center_y + pad_y
            start_x = center_int_x - center_x + pad_x
            crop = padded[
                frame_idx,
                start_y : start_y + big_rows,
                start_x : start_x + big_cols,
            ]
        else:
            crop = _center_pad_or_crop(particle_stack[idx], (big_rows, big_cols))

        crop = _transform_particle_crop(
            crop,
            angle_degrees=float(angle[idx]),
            shift_y=float(center_int_y) - float(y[idx]),
            shift_x=float(center_int_x) - float(x[idx]),
            quick=quick,
        )

        if xtra > 0:
            crop = crop[xtra : xtra + crop_rows, xtra : xtra + crop_cols]

        result[idx] = crop

    return np.asarray(result, dtype=np.float64)


def construct_particle_stack(
    image_target: Array,
particle_images : ndarray
        Either a 2D template, which sets the crop size and is reused for every
        particle (the usual first call after detection), or one image per
        particle ``(particles, rows, cols)``, which must match ``len(locs)``.
        A particle's image is used instead of a crop when its ``frame`` is not
        in ``image_target``.
    locs: pd.DataFrame,
    *,
    quick: bool = False,
    xtra: int = 20,
) -> FloatArray:
    """
    Construct particle-centred crops from an AFM image or movie.

    Parameters
    ----------
    image_target : ndarray
        Full AFM image or frame-first stack ``(frames, rows, cols)``.
particle_images : ndarray
        Either a 2D template, which sets the crop size and is reused for every
        particle (the usual first call after detection), or one image per
        particle ``(particles, rows, cols)``, which must match ``len(locs)``.
        A particle's image is used instead of a crop when its ``frame`` is not
        in ``image_target``.
    locs : pandas.DataFrame
        Detector table with columns ``x``, ``y``, ``frame`` and optionally
        ``angle``.  Coordinates and frame numbers are 0-based.  ``angle`` is
        the rotation in degrees applied to each crop, positive = anticlockwise
        (as MATLAB ``imrotate``); it is the detector's ``angle`` column, which
        ``align_iterate`` updates.  Other columns are ignored.
    quick : bool, default False
        Faster transform: linear instead of cubic interpolation for the
        sub-pixel shift (MATLAB's quick branch).  MATLAB uses it for the first
        stack after detection; ``align_iterate`` uses the default.
    xtra : int, default 20
        Extra border in pixels cut around each crop before rotating, so the
        rotated corners are filled with image data rather than zeros.  It is
        trimmed from the result.

    Returns
    -------
    ndarray
        Particle image stack ``(particles, rows, cols)``.  A 2D
        ``particle_images`` is treated as one particle, but the result is
        always 3D so no particle is dropped.

    Raises
    ------
    TypeError
        If ``locs`` is not a :class:`pandas.DataFrame`.
    ValueError
        If required columns are missing, the number of rows does not match
        ``particle_images``, coordinates or frame numbers are invalid, or
        ``xtra`` is negative.

    Notes
    -----
    Each particle is placed at the centre pixel of its crop,
    ``(rows // 2, cols // 2)``: ``(10, 10)`` for both a 21x21 and a 20x20
    crop.  Fractional coordinates are applied as a sub-pixel shift.

    Areas of the crop outside the image are filled with 0, as are NaN/inf
    pixels.  A missing or NaN ``angle`` counts as 0.  If a particle's ``frame``
    is not in ``image_target``, its image from ``particle_images`` is used
    instead.
    """
    if not isinstance(locs, pd.DataFrame):
        raise TypeError("locs must be a pandas DataFrame with x, y and frame columns")

    missing = {"x", "y", "frame"} - set(locs.columns)
    if missing:
        raise ValueError(
            "locs is missing required columns: " + ", ".join(sorted(missing))
        )

    image_stack = _as_stack(image_target, name="image_target")
    particle_stack = _as_stack(particle_images, name="particle_images")

    if int(xtra) < 0:
        raise ValueError("xtra must be non-negative")

    if len(locs) != particle_stack.shape[0]:
        raise ValueError("locs rows must match the number of particle images")

    x = locs["x"].to_numpy(dtype=np.float64)
    y = locs["y"].to_numpy(dtype=np.float64)
    frame_values = locs["frame"].to_numpy(dtype=np.float64)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("locs x and y must be finite")
    if not np.isfinite(frame_values).all():
        raise ValueError("locs frame index must be finite")

    rounded = _matlab_round(frame_values)
    if not np.array_equal(frame_values, rounded):
        raise ValueError("locs frame index must be an integer")
    if np.any(frame_values < 0):
        raise ValueError("locs frame index must be non-negative")

    if "angle" in locs.columns:
        angle = np.nan_to_num(
            locs["angle"].to_numpy(dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    else:
        angle = np.zeros(len(locs), dtype=np.float64)

    return _construct_particle_stack(
        image_stack,
        particle_stack,
        x,
        y,
        rounded.astype(np.intp),
        angle,
        quick=bool(quick),
        xtra=int(xtra),
    )


construct_particle_stack.__version__ = "0.1.0"  # type: ignore[attr-defined]

__all__ = ["construct_particle_stack"]
