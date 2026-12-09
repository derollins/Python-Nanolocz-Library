"""
Particle-stack construction for AFM workflows.

This module ports MATLAB ``ConstructParticleStack.m`` from NanoLocz-lib 2025.

Given a full AFM image/movie and a table of particle localisations, it extracts
particle-centred crops, applies the per-particle rotation and sub-pixel
centring correction stored in the table, and returns a particle image stack.

Conventions
-----------
- ``img`` is a 2D image or frame-first ``(frames, rows, cols)`` stack.
- ``particle_images`` is either a 2D template used for every particle, or a
  particle-first ``(particles, rows, cols)`` stack; its spatial shape is the
  crop shape.
- Coordinates and frame numbers are 0-based, matching the detector table.
- ``angle`` is positive anticlockwise, as MATLAB ``imrotate``.
- Rotation and sub-pixel correction share the integer crop centre.
- Fallback images are returned without reapplying stored transforms.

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

import warnings
from math import remainder
from typing import Any

import numpy as np
import pandas as pd  # type: ignore  # stubs optional; suppress import-untyped
from scipy.ndimage import affine_transform, shift
from scipy.special import cosdg, sindg

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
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


def _transform_particle_crop(
    crop: Array,
    angle_degrees: float,
    shift_y: float,
    shift_x: float,
    *,
    quick: bool,
) -> FloatArray:
    """Rotate about the integer crop centre and correct fractional localisation.

    Positive angles rotate anticlockwise on screen. The input shifts are
    expressed in the original image's (row, col) coordinates. Rotate the
    correction vector into the crop coordinate system before translating.
    Both branches use cubic rotation; quick uses linear translation.
    """
    arr = np.asarray(crop, dtype=np.float64)
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # Work in (row, col) coordinates, not Cartesian (x, y).
    # Degree-based trigonometry gives exact values at right angles.
    theta = remainder(angle_degrees, 360.0)
    c = float(cosdg(theta))
    s = float(sindg(theta))
    rotation = np.array([[c, -s], [s, c]], dtype=np.float64)

    # scipy.ndimage.affine_transform maps output coordinates to input
    # coordinates, so it needs the inverse of the forward rotation.
    # Use the documented integer centre, including for even-sized crops.
    pivot = np.asarray(arr.shape, dtype=np.float64) // 2
    inverse = rotation.T
    offset = pivot - inverse @ pivot

    rotated = affine_transform(
        arr,
        matrix=inverse,
        offset=offset,
        output_shape=arr.shape,
        order=3,
        mode="constant",
        cval=0.0,
        prefilter=True,
    )

    # A correction measured in the original frame must rotate with the crop.
    correction = rotation @ np.array([shift_y, shift_x], dtype=np.float64)
    shifted = shift(
        rotated,
        shift=(float(correction[0]), float(correction[1])),
        order=1 if quick else 3,
        mode="constant",
        cval=0.0,
        prefilter=not quick,
    )
    return np.asarray(shifted, dtype=np.float64)


def _construct_particle_stack(
    image_stack: FloatArray,
    particle_stack: FloatArray | None,
    template: FloatArray | None,
    x: FloatArray,
    y: FloatArray,
    frame: FloatArray,
    angle: FloatArray,
    *,
    quick: bool,
    xtra: int,
) -> tuple[FloatArray, list[int]]:
    """Crop, rotate and centre every particle.

    Returns the 3D stack and the row positions that used the fallback image.
    """
    n_frames = image_stack.shape[0]
    n_particles = int(x.size)

    if template is not None:
        crop_rows, crop_cols = template.shape
    else:
        assert particle_stack is not None
        crop_rows, crop_cols = particle_stack.shape[1], particle_stack.shape[2]

    result = np.zeros((n_particles, crop_rows, crop_cols), dtype=np.float64)
    fallback_rows: list[int] = []
    if n_particles == 0:
        return result, fallback_rows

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

    for idx in range(n_particles):
        frame_idx = int(frame[idx])
        center_int_y = int(_matlab_round(y[idx]))
        center_int_x = int(_matlab_round(x[idx]))

        start_y: int | None = None
        start_x: int | None = None
        if 0 <= frame_idx < n_frames:
            start_y = center_int_y - center_y + pad_y
            start_x = center_int_x - center_x + pad_x

        if (
            start_y is not None
            and start_x is not None
            and 0 <= start_y
            and 0 <= start_x
            and start_y + big_rows <= padded.shape[1]
            and start_x + big_cols <= padded.shape[2]
        ):
            crop = padded[
                frame_idx,
                start_y : start_y + big_rows,
                start_x : start_x + big_cols,
            ]
        else:
            if template is not None:
                source = template
            else:
                assert particle_stack is not None
                source = particle_stack[idx]
            # Fallback images are already in particle coordinates.
            # Do not apply the accumulated rotation or translation again.
            result[idx] = source
            fallback_rows.append(idx)
            continue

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

    return np.asarray(result, dtype=np.float64), fallback_rows


def construct_particle_stack(
    img: Array,
    particle_images: Array,
    locs: pd.DataFrame,
    *,
    quick: bool = False,
    xtra: int = 20,
) -> FloatArray:
    """
    Construct particle-centred crops from an AFM image or movie.

    Parameters
    ----------
    img : ndarray
        Full AFM image or frame-first stack ``(frames, rows, cols)``.
    particle_images : ndarray
        Either a 2D template, which sets the crop size and is reused for every
        particle (the usual first call after detection), or one image per
        particle ``(particles, rows, cols)``, which must match ``len(locs)``.
        If a non-negative frame is out of range or a crop cannot be extracted
        from the padded image, the supplied template or corresponding particle
        image is returned without another rotation or translation.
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
        Non-negative integer border in pixels added around each crop before
        rotating, to reduce zero-filled corners. It is trimmed from the result.

    Returns
    -------
    ndarray
        One crop per row of ``locs``, with shape ``(len(locs), rows, cols)``.
        ``result[i]`` is the crop for ``locs.iloc[i]``; its detection id is
        ``locs.index[i]``.  The stack does not store ids, so keep ``locs`` with
        it and don't reorder one without the other.

    Raises
    ------
    TypeError
        If ``locs`` is not a :class:`pandas.DataFrame` or ``quick`` is not a
        boolean.
    ValueError
        If required columns are missing or used column names are duplicated,
        image ranks or spatial dimensions are invalid, a per-particle stack
        does not match ``len(locs)``, coordinates or frame numbers are invalid,
        or ``xtra`` is not a non-negative integer.

    Warns
    -----
    RuntimeWarning
        If any particle uses the fallback image, listing their ``locs`` ids.

    Notes
    -----
    Each particle is placed at the centre pixel of its crop,
    ``(rows // 2, cols // 2)``: ``(10, 10)`` for both a 21x21 and a 20x20
    crop. Rotation uses this same integer centre. Fractional coordinates
    are corrected in the rotated crop's coordinate system.

    Areas outside the source image are zero padded. NaN and infinite source
    pixels are replaced with zero before interpolation. Missing or non-finite
    angles count as zero. Negative frame indices are invalid; non-negative
    out-of-range frames and positions for which the padded crop cannot be
    extracted use the supplied fallback image without further transformation
    (apart from replacing non-finite pixels with zero), and a single
    ``RuntimeWarning`` lists the ids of those particles.

    Differences from MATLAB ``ConstructParticleStack.m``:

    - The sub-pixel correction is rotated with the crop before it is applied, so
      the particle stays centred at any angle. MATLAB applies the unrotated
      correction after rotating, which leaves the particle slightly off-centre
      at large angles.
    - Fallback images are returned unchanged. MATLAB rotates and shifts them by
      the stored angle and correction, but they are already in particle
      coordinates, so in ``align_iterate`` that would rotate them twice.
    """
    if not isinstance(locs, pd.DataFrame):
        raise TypeError("locs must be a pandas DataFrame with x, y and frame columns")

    missing = {"x", "y", "frame"} - set(locs.columns)
    if missing:
        raise ValueError(
            "locs is missing required columns: " + ", ".join(sorted(missing))
        )

    used_columns = locs.columns[locs.columns.isin(["x", "y", "frame", "angle"])]
    if not used_columns.is_unique:
        raise ValueError("locs x, y, frame and angle columns must be unique")

    if not isinstance(quick, (bool, np.bool_)):
        raise TypeError("quick must be a boolean")
    if isinstance(xtra, (bool, np.bool_)) or not isinstance(xtra, (int, np.integer)):
        raise ValueError("xtra must be a non-negative integer")
    if xtra < 0:
        raise ValueError("xtra must be non-negative")

    image_stack = _as_stack(img, name="img")
    if any(size == 0 for size in image_stack.shape[-2:]):
        raise ValueError("img spatial dimensions must be positive")

    template: FloatArray | None
    particle_stack: FloatArray | None
    particle_array = np.asarray(particle_images, dtype=np.float64)
    if particle_array.ndim == 2:
        template = np.asarray(
            np.nan_to_num(particle_array, nan=0.0, posinf=0.0, neginf=0.0),
            dtype=np.float64,
        )
        particle_stack = None
    elif particle_array.ndim == 3:
        particle_stack = np.asarray(
            np.nan_to_num(particle_array, nan=0.0, posinf=0.0, neginf=0.0),
            dtype=np.float64,
        )
        template = None
    else:
        raise ValueError(
            f"particle_images must be 2D or 3D, got shape {particle_array.shape}"
        )

    if any(size == 0 for size in particle_array.shape[-2:]):
        raise ValueError("particle_images spatial dimensions must be positive")

    if particle_stack is not None and len(locs) != particle_stack.shape[0]:
        raise ValueError("locs rows must match the number of particle images")

    x = locs["x"].to_numpy(dtype=np.float64)
    y = locs["y"].to_numpy(dtype=np.float64)
    frame_values = locs["frame"].to_numpy(dtype=np.float64)

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("locs x and y must be finite")
    if not np.isfinite(frame_values).all():
        raise ValueError("locs frame index must be finite")

    if not np.array_equal(frame_values, np.trunc(frame_values)):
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

    stack, fallback_rows = _construct_particle_stack(
        image_stack,
        particle_stack,
        template,
        x,
        y,
        frame_values,
        angle,
        quick=bool(quick),
        xtra=int(xtra),
    )
    if fallback_rows:
        ids = locs.index[fallback_rows].tolist()
        warnings.warn(
            f"{len(ids)} particle(s) could not be cropped from img (outside the "
            f"image or frame out of range); their particle image was used "
            f"instead. ids: {ids}",
            RuntimeWarning,
            stacklevel=2,
        )
    return stack


construct_particle_stack.__version__ = "0.1.0"  # type: ignore[attr-defined]

__all__ = ["construct_particle_stack"]
