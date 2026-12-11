"""
Image and movie alignment for AFM workflows.

This module ports NanoLocz ``align_trans.m``, ``align_rot.m``,
``align_movie.m`` and ``align_iterate.m``.  It estimates per-frame translation,
per-frame rotation, and movie drift between an image/stack and a reference
image, and iteratively aligns particle crops.

Conventions
-----------
- Stacks are frame-first ``(frames, rows, cols)``; a 2D image is treated as a
  single frame.
- Frames are 0-based, matching the rest of pnanolocz and the detector table.
- ``dx`` is the column/horizontal displacement of each frame relative to the
  reference and ``dy`` the row/vertical displacement, following NanoLocz's
  x/y convention.  To correct an image, use ``shift=(-dy, -dx)`` with
  :func:`scipy.ndimage.shift`.

Outputs
-------
The public functions validate their inputs once, then return a
:class:`pandas.DataFrame` containing only the columns they compute:

    align_trans  -> frame, dx, dy
    align_rot    -> frame, angle
    align_movie  -> frame, dx, dy

Empty input returns an empty table with the same columns.  The computation
itself is done by private, array-based functions (``_align_translation``,
``_align_rotation``, ``_align_movie``) that return the frozen
:class:`Translation` / :class:`Rotation` records, so other code can reuse the
results without a DataFrame.  :func:`im_to_polar` is the one image-valued
operation and returns a NumPy array directly.

Notes
-----
``align_trans`` and ``align_rot`` compare a reference with images of the same
shape and raise ``ValueError`` otherwise.  ``align_movie`` is the function for
whole movies with a cropped reference: pass the crop as ``ref`` and its
top-left corner in the frame as ``ref_origin``.

The implementations follow the MATLAB NanoLocz algorithms, including the
``pixel_shift`` local-search window and the two rotation methods
(``'rotate'`` and ``'polar'``).  The spatial sub-pixel refinement uses a
parabolic fit around the correlation peak instead of the MATLAB zoom
convention, and SciPy interpolation and optimisation are not bitwise identical
to MATLAB, so small numerical differences are expected.

Authors
-------
- MATLAB ``align_trans.m``, ``align_rot.m``, ``align_movie.m``:
  George R. Heath (NanoLocz).
- Python port: Wang-1971.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore  # stubs optional; suppress import-untyped
from scipy.interpolate import interp1d
from scipy.ndimage import (
    gaussian_filter,
    map_coordinates,
    rotate,
    shift as scipy_shift,
    zoom,
)
from scipy.optimize import minimize_scalar
from skimage.registration import phase_cross_correlation

from pnanolocz.construct_particle_stack import (
    _transform_particle_crop,
    construct_particle_stack,
)
from pnanolocz.correlation import normxcorr2

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.intp]]
Array = np.ndarray[Any, Any]

CorrelationMethod = Literal["ncc", "fft"]
RotationMethod = Literal["rotate", "polar"]


@dataclass(frozen=True, slots=True)
class Translation:
    """
    Per-frame translation record.

    Attributes
    ----------
    frame : ndarray of intp
        0-based frame number.
    dx : ndarray of float64
        Horizontal (column) displacement of the frame.
    dy : ndarray of float64
        Vertical (row) displacement of the frame.
    """

    frame: IntArray
    dx: FloatArray
    dy: FloatArray

    def __len__(self) -> int:
        """Return the number of frames."""
        return int(self.frame.size)

    def as_dict(self) -> dict[str, np.ndarray[Any, Any]]:
        """Return the record as a ``{name: array}`` dict."""
        return {"frame": self.frame, "dx": self.dx, "dy": self.dy}


@dataclass(frozen=True, slots=True)
class Rotation:
    """
    Per-frame rotation record.

    Attributes
    ----------
    frame : ndarray of intp
        0-based frame number.
    angle : ndarray of float64
        Estimated rotation angle in degrees.
    """

    frame: IntArray
    angle: FloatArray

    def __len__(self) -> int:
        """Return the number of frames."""
        return int(self.frame.size)

    def as_dict(self) -> dict[str, np.ndarray[Any, Any]]:
        """Return the record as a ``{name: array}`` dict."""
        return {"frame": self.frame, "angle": self.angle}


TRANSLATION_COLUMNS = tuple(field.name for field in fields(Translation))
ROTATION_COLUMNS = tuple(field.name for field in fields(Rotation))


def _as_stack(img: Array, *, name: str = "img") -> FloatArray:
    """
    Return ``img`` as a frame-first ``(frames, rows, cols)`` float64 stack.

    A 2D image is promoted to a single-frame stack.  Non-finite values are
    replaced with zero, matching the MATLAB preprocessing.

    Parameters
    ----------
    img : ndarray
        2D image or frame-first 3D stack.
    name : str, default 'img'
        Name used in the error message for a bad rank.

    Returns
    -------
    ndarray
        Frame-first float64 stack with finite values.
    """
    arr = np.nan_to_num(
        np.asarray(img, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if arr.ndim == 2:
        return arr[np.newaxis, :, :]

    if arr.ndim != 3:
        raise ValueError(f"{name} must be 2D or 3D, got shape {arr.shape}")

    return arr


def _as_image(img: Array, *, name: str = "ref") -> FloatArray:
    """
    Return ``img`` as a 2D float64 image with non-finite values zeroed.

    Parameters
    ----------
    img : ndarray
        2D image.
    name : str, default 'ref'
        Name used in the error message.

    Returns
    -------
    ndarray
        2D float64 image with finite values.
    """
    arr = np.nan_to_num(
        np.asarray(img, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape {arr.shape}")

    return arr


def _require_same_shape(stack: FloatArray, ref: FloatArray) -> None:
    """Raise ``ValueError`` unless ``ref`` matches the frame shape of ``stack``."""
    if ref.shape != stack.shape[1:]:
        raise ValueError(
            "ref must have the same shape as the image frames, "
            f"got ref {ref.shape} and frames {stack.shape[1:]}"
        )


def _method_key(method: str, allowed: set[str]) -> str:
    """Return the lower-case method name and validate it."""
    key = str(method).strip().lower()
    if key not in allowed:
        options = " or ".join(repr(item) for item in sorted(allowed))
        raise ValueError(f"method must be {options}, got {method!r}")
    return key


def _validate_angle_range(
    angle_range: tuple[float, float] | list[float],
) -> tuple[float, float]:
    """Validate and normalise a two-element angle range."""
    if len(angle_range) != 2:
        raise ValueError("angle_range must contain two values")

    low = float(angle_range[0])
    high = float(angle_range[1])

    if not np.isfinite(low) or not np.isfinite(high):
        raise ValueError("angle_range values must be finite")
    if high <= low:
        raise ValueError("angle_range must satisfy min < max")

    return low, high


def _validate_pixel_shift(pixel_shift: float) -> float:
    """Validate the local-search displacement limit."""
    value = float(pixel_shift)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("pixel_shift must be finite and non-negative")
    return value


def _validate_filt_cr(filt_cr: float) -> float:
    """Validate the Gaussian sigma applied to the correlation maps."""
    value = float(filt_cr)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("filt_cr must be finite and non-negative")
    return value


def _validate_ref_origin(
    ref_origin: tuple[float, float] | None,
) -> tuple[float, float]:
    """Return the validated top-left corner of a (possibly cropped) reference."""
    if ref_origin is None:
        return 0.0, 0.0
    if len(ref_origin) != 2:
        raise ValueError("ref_origin must contain two values")
    x_origin = float(ref_origin[0])
    y_origin = float(ref_origin[1])
    if not np.isfinite(x_origin) or not np.isfinite(y_origin):
        raise ValueError("ref_origin values must be finite")
    return x_origin, y_origin


def _peak_abs(corr: Array) -> tuple[int, int]:
    """Return the row/column index of the maximum absolute correlation."""
    idx = int(np.nanargmax(np.abs(corr)))
    row, col = np.unravel_index(idx, corr.shape)
    return int(row), int(col)


def _peak_max(corr: Array) -> tuple[int, int]:
    """Return the row/column index of the maximum signed correlation."""
    idx = int(np.nanargmax(corr))
    row, col = np.unravel_index(idx, corr.shape)
    return int(row), int(col)


def _parabolic_offset(corr: Array, y: int, x: int) -> tuple[float, float]:
    """Refine an integer correlation peak with a 3x3 parabolic fit.

    This is the Python-native sub-pixel estimator, used instead of MATLAB's
    100x zoom.  A peak on the border cannot be refined and returns zero
    offsets.

    Returns
    -------
    tuple of float
        ``(x_offset, y_offset)`` in pixels, each clipped to ``[-0.5, 0.5]``.
    """
    rows, cols = corr.shape
    if not (0 < x < cols - 1 and 0 < y < rows - 1):
        return 0.0, 0.0

    left = float(corr[y, x - 1])
    center = float(corr[y, x])
    right = float(corr[y, x + 1])
    up = float(corr[y - 1, x])
    down = float(corr[y + 1, x])

    denom_x = left - 2.0 * center + right
    denom_y = up - 2.0 * center + down

    x_offset = (
        0.5 * (left - right) / denom_x if abs(denom_x) > np.finfo(float).eps else 0.0
    )
    y_offset = (
        0.5 * (up - down) / denom_y if abs(denom_y) > np.finfo(float).eps else 0.0
    )

    return (
        float(np.clip(x_offset, -0.5, 0.5)),
        float(np.clip(y_offset, -0.5, 0.5)),
    )


def _zoom_peak_offset(
    corr: Array,
    y: int,
    x: int,
    *,
    half_window: int = 3,
    zoom_factor: int = 100,
    signed: bool = False,
) -> tuple[float, float]:
    """Refine a peak by bicubic zoom of a local correlation window.

    Parameters
    ----------
    corr : ndarray
        Correlation map.
    y, x : int
        Integer peak location.
    half_window : int, default 3
        Half-size of the local window.
    zoom_factor : int, default 100
        Bicubic zoom factor.
    signed : bool, default False
        Use the maximum signed correlation instead of the maximum absolute
        value.

    Returns
    -------
    tuple of float
        ``(x_offset, y_offset)`` in pixels relative to ``(x, y)``.
    """
    y0 = max(0, int(y) - half_window)
    y1 = min(corr.shape[0], int(y) + half_window + 1)
    x0 = max(0, int(x) - half_window)
    x1 = min(corr.shape[1], int(x) + half_window + 1)

    if (y1 - y0) < 3 or (x1 - x0) < 3:
        return 0.0, 0.0

    clip = corr[y0:y1, x0:x1]
    zoomed = zoom(clip, zoom=zoom_factor, order=3)

    yp, xp = _peak_max(zoomed) if signed else _peak_abs(zoomed)

    scale_x = (clip.shape[1] - 1) / (zoomed.shape[1] - 1)
    scale_y = (clip.shape[0] - 1) / (zoomed.shape[0] - 1)
    x_offset = float(xp) * scale_x - float(x - x0)
    y_offset = float(yp) * scale_y - float(y - y0)
    return x_offset, y_offset


def _corr2(a: Array, b: Array) -> float:
    """Return the Pearson correlation coefficient, like MATLAB ``corr2``."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)

    av = aa - float(np.mean(aa))
    bv = bb - float(np.mean(bb))
    denom = float(np.sqrt(np.sum(av**2) * np.sum(bv**2)))

    if denom <= np.finfo(float).eps:
        return 0.0

    return float(np.sum(av * bv) / denom)


def _cross_corr_shifts(
    stack: FloatArray,
    ref: FloatArray,
    *,
    pixel_shift: float,
    sub_pix: bool,
    filt_cr: float = 0.0,
    window_offset: int = 0,
    effective_shape: tuple[float, float] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """
    Return per-frame ``(x, y)`` displacements from normalized cross-correlation.

    Parameters
    ----------
    stack : ndarray
        Frame-first ``(frames, rows, cols)`` stack of cleaned images.
    ref : ndarray
        Cleaned 2D reference image; may be a crop when ``effective_shape`` is
        given.
    pixel_shift : float
        Maximum local-search drift.  When 0 the peak is searched in the whole
        correlation map.
    sub_pix : bool
        Refine the integer peak with :func:`_parabolic_offset`.
    filt_cr : float
        Gaussian sigma applied to each correlation map.  ``0`` disables it.
    window_offset : int
        Extra pixels added to the local-search half-window.  ``align_movie``
        uses 1 to match the MATLAB ``align_movie.m`` window.
    effective_shape : tuple of float, optional
        ``(rows, cols)`` reference corner used to express the displacements in
        full-frame coordinates.  Defaults to the frame shape.  For a crop at
        ``ref_origin=(x, y)`` it is ``(y + ref.shape[0], x + ref.shape[1])``.

    Returns
    -------
    tuple of ndarray
        Per-frame ``(x, y)`` displacements relative to the reference.
    """
    n_frames = stack.shape[0]
    rows = float(stack.shape[1])
    cols = float(stack.shape[2])

    if effective_shape is not None:
        rows = float(effective_shape[0])
        cols = float(effective_shape[1])

    window = int(round(float(pixel_shift) + window_offset))

    x_peak = np.zeros(n_frames, dtype=np.float64)
    y_peak = np.zeros(n_frames, dtype=np.float64)
    x_offset = np.zeros(n_frames, dtype=np.float64)
    y_offset = np.zeros(n_frames, dtype=np.float64)
    xw = np.zeros(n_frames, dtype=np.float64)
    yw = np.zeros(n_frames, dtype=np.float64)

    for idx in range(n_frames):
        corr = normxcorr2(ref, stack[idx])

        if filt_cr > 0:
            corr = gaussian_filter(corr, sigma=float(filt_cr), mode="nearest")

        corr_rows, corr_cols = corr.shape
        y0, x0 = _peak_abs(corr)

        if pixel_shift > 0 and idx > 0:
            prev_y = int(round(y_peak[idx - 1]))
            prev_x = int(round(x_peak[idx - 1]))

            y_start = prev_y - window + 1
            y_end = prev_y + window
            x_start = prev_x - window + 1
            x_end = prev_x + window

            if 0 <= y_start < y_end <= corr_rows and 0 <= x_start < x_end <= corr_cols:
                local = corr[y_start:y_end, x_start:x_end]
                ly, lx = _peak_abs(local)

                xw[idx] = (lx + 1) - window
                yw[idx] = (ly + 1) - window

                x_peak[idx] = x_peak[0] + np.sum(xw[: idx + 1])
                y_peak[idx] = y_peak[0] + np.sum(yw[: idx + 1])
            else:
                x_peak[idx] = float(x0)
                y_peak[idx] = float(y0)
        else:
            x_peak[idx] = float(x0)
            y_peak[idx] = float(y0)

        if sub_pix:
            xo, yo = _parabolic_offset(
                corr,
                int(round(y_peak[idx])),
                int(round(x_peak[idx])),
            )
            x_offset[idx] = xo
            y_offset[idx] = yo

    x = (x_peak + 1.0) + x_offset - cols
    y = (y_peak + 1.0) + y_offset - rows
    return (
        np.asarray(x, dtype=np.float64),
        np.asarray(y, dtype=np.float64),
    )


def _fft_shifts(
    stack: FloatArray,
    ref: FloatArray,
    *,
    upsample_factor: int = 100,
) -> tuple[FloatArray, FloatArray]:
    """
    Return per-frame ``(x, y)`` displacements from FFT cross-correlation.

    ``ref`` must have the same shape as the frames; the public functions
    enforce that.

    Returns
    -------
    tuple of ndarray
        Per-frame ``(x, y)`` displacements relative to the reference.
    """
    n_frames = stack.shape[0]
    x = np.zeros(n_frames, dtype=np.float64)
    y = np.zeros(n_frames, dtype=np.float64)

    for idx in range(n_frames):
        shift, _, _ = phase_cross_correlation(  # type: ignore[no-untyped-call]
            ref,
            stack[idx],
            upsample_factor=int(upsample_factor),
            normalization=None,
        )
        y[idx] = -float(shift[0])
        x[idx] = -float(shift[1])

    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


def _align_translation(
    stack: FloatArray,
    ref: FloatArray,
    *,
    pixel_shift: float,
    sub_pix: bool,
    method: str,
) -> Translation:
    """
    Estimate per-frame translation on cleaned arrays.

    Parameters
    ----------
    stack : ndarray
        Frame-first ``(frames, rows, cols)`` stack of finite float images.
    ref : ndarray
        Finite 2D reference image with the same shape as the frames.
    pixel_shift : float
        Validated local-search drift limit.
    sub_pix : bool
        Enable sub-pixel refinement for the spatial correlation branch.
    method : {'ncc', 'fft'}
        Lower-case, validated correlation method.

    Returns
    -------
    Translation
        One entry per frame, with displacements relative to ``ref``.
    """
    if method == "fft":
        x, y = _fft_shifts(stack, ref)
    else:
        x, y = _cross_corr_shifts(
            stack,
            ref,
            pixel_shift=pixel_shift,
            sub_pix=sub_pix,
        )

    return Translation(
        frame=np.arange(x.size, dtype=np.intp),
        dx=np.asarray(x, dtype=np.float64),
        dy=np.asarray(y, dtype=np.float64),
    )


def align_trans(
    img: Array,
    ref: Array,
    *,
    pixel_shift: float = 0.0,
    sub_pix: bool = True,
    method: CorrelationMethod = "ncc",
) -> pd.DataFrame:
    """
    Estimate per-frame translation displacements relative to a reference.

    Parameters
    ----------
    img : ndarray
        2D image or frame-first 3D stack ``(frames, rows, cols)``.
    ref : ndarray
        2D reference image.  Must have the same shape as the frames.
    pixel_shift : float, default 0.0
        Maximum local-search drift.  If > 0, frames after the first are
        searched around the previous correlation peak.
    sub_pix : bool, default True
        Enable sub-pixel refinement for ``'ncc'``.
    method : {'ncc', 'fft'}, default 'ncc'
        Correlation method: normalized cross-correlation or FFT
        cross-correlation.

    Returns
    -------
    pandas.DataFrame
        One row per frame with columns ``frame, dx, dy`` (0-based frames).
        ``dx``/``dy`` are displacement of the frame relative to ``ref``.

    Raises
    ------
    ValueError
        If ``ref`` does not have the same shape as the frames, or an argument
        is invalid.

    Notes
    -----
    The returned values are displacements, not corrections: to move a frame
    back onto the reference, pass ``shift=(-dy, -dx)`` to
    :func:`scipy.ndimage.shift`.

    ``'ncc'`` takes the peak of the absolute normalized cross-correlation
    between each frame and ``ref``.  With ``pixel_shift=0`` every frame is
    searched independently.  With ``pixel_shift > 0`` each frame is searched
    within +/- (``round(pixel_shift)`` - 1) px of the previous frame's peak,
    as in MATLAB ``align_trans.m``; the half-width is
    ``round(pixel_shift) - 1``, so a one-pixel window cannot follow a changing
    peak.  A frame whose window would leave the correlation map falls back to
    a global search.

    ``sub_pix`` refines the integer peak with a 3-point parabolic fit per axis
    (clipped to +/-0.5 px; peaks on the map border are not refined) instead of
    MATLAB's 100x zoom.

    ``'fft'`` uses FFT cross-correlation with an upsampling factor of 100,
    giving a nominal shift resolution of 0.01 px, and ignores ``pixel_shift``
    and ``sub_pix``.  It treats images as periodic, so shifts larger than half
    the frame wrap around.

    Non-finite values are set to 0 before correlating.
    """
    stack = _as_stack(img)
    reference = _as_image(ref)
    _require_same_shape(stack, reference)
    result = _align_translation(
        stack,
        reference,
        pixel_shift=_validate_pixel_shift(pixel_shift),
        sub_pix=bool(sub_pix),
        method=_method_key(method, {"ncc", "fft"}),
    )
    return pd.DataFrame(result.as_dict())


def im_to_polar(
    image: Array,
    r_min: float,
    r_max: float,
    radial_samples: int,
    angular_samples: int,
) -> FloatArray:
    """
    Convert a rectangular image to a polar image.

    Parameters
    ----------
    image : ndarray
        2D image.  Non-finite values are replaced with zero.
    r_min : float
        Inner radius, in units of half the image size.
    r_max : float
        Outer radius, in units of half the image size.
    radial_samples : int
        Number of radial samples, i.e. rows in the returned image.
    angular_samples : int
        Number of angular samples, i.e. columns in the returned image.

    Returns
    -------
    ndarray
        Polar image with shape ``(radial_samples, angular_samples)``, where
        rows follow the radius from ``r_min`` to ``r_max`` and columns follow
        the angle from 0 to 2 pi.

    Raises
    ------
    ValueError
        If ``image`` is not 2D, the sample counts are not positive, or either
        radius is not finite.

    Notes
    -----
    Adapted from the polar unwrapping used by NanoLocz ``align_rot.m``
    (George R. Heath); the Python port is by Wang-1971.
    """
    img = _as_image(image, name="image")

    if int(radial_samples) < 1 or int(angular_samples) < 1:
        raise ValueError("radial_samples and angular_samples must be positive")
    if not np.isfinite(float(r_min)) or not np.isfinite(float(r_max)):
        raise ValueError("r_min and r_max must be finite")

    rows, cols = img.shape
    om = (rows + 1.0) / 2.0
    on = (cols + 1.0) / 2.0
    sx = (rows - 1.0) / 2.0
    sy = (cols - 1.0) / 2.0

    r = np.linspace(
        float(r_min),
        float(r_max),
        int(radial_samples),
        dtype=np.float64,
    )
    theta = np.arange(int(angular_samples), dtype=np.float64) * (
        2.0 * np.pi / float(angular_samples)
    )

    rr, tt = np.meshgrid(r, theta, indexing="ij")
    x = rr * np.cos(tt)
    y = rr * np.sin(tt)

    row_coords = x * sx + (om - 1.0)
    col_coords = y * sy + (on - 1.0)

    polar = map_coordinates(
        img,
        [row_coords, col_coords],
        order=1,
        mode="nearest",
    )
    return np.asarray(polar, dtype=np.float64)


def _rotation_corr(
    ref: FloatArray,
    target: FloatArray,
    angle_range: tuple[float, float],
) -> float:
    """Return the angle (degrees) to rotate ``target`` onto ``ref``.

    The angle is found by rotating ``target`` across ``angle_range`` and taking
    the highest Pearson correlation, refined by cubic interpolation of the
    scan.
    """
    min_angle, max_angle = float(angle_range[0]), float(angle_range[1])
    step = 0.2 if (max_angle - min_angle) <= 20 else 0.5
    angles = np.arange(min_angle, max_angle + (0.5 * step), step, dtype=np.float64)

    corrs = np.zeros(angles.size, dtype=np.float64)
    for idx, angle in enumerate(angles):
        rotated = rotate(
            target,
            angle=float(angle),
            reshape=False,
            order=3,
            mode="constant",
            cval=0.0,
            prefilter=True,
        )
        corrs[idx] = _corr2(rotated, ref)

    best_idx = int(np.argmax(corrs))
    best_angle = float(angles[best_idx])

    # Refine the discrete maximum on a cubic interpolation of the scan.
    interp_kind = "cubic" if angles.size >= 4 else "linear"
    interpolant = interp1d(
        angles,
        corrs,
        kind=interp_kind,
        bounds_error=False,
        fill_value="extrapolate",
        assume_sorted=True,
    )

    lo = max(min_angle, best_angle - step * 2.0)
    hi = min(max_angle, best_angle + step * 2.0)

    if hi > lo:
        result = minimize_scalar(
            lambda a: -float(interpolant(float(a))),
            bounds=(lo, hi),
            method="bounded",
        )
        if result.success and np.isfinite(result.x):
            best_angle = float(result.x)

    return float(np.clip(best_angle, -360.0, 360.0))


def _polar_corr(
    ref: FloatArray,
    target: FloatArray,
    angle_range: tuple[float, float],
) -> float:
    """Return the angle (degrees) to rotate ``target`` onto ``ref``.

    The angle is found by correlating polar transforms of both images on a
    1 degree grid and refining the peak by bicubic zoom.
    """
    min_angle, max_angle = float(angle_range[0]), float(angle_range[1])

    angle_samples = 360
    radial_samples = max(int(round(min(ref.shape) / 3.0)), 8)
    zoom_factor = 100

    ref_polar = im_to_polar(ref, 0.0, 1.0, radial_samples, angle_samples)
    target_polar = im_to_polar(target, 0.0, 1.0, radial_samples, angle_samples)

    half = angle_samples // 2
    ref_tiled = np.concatenate(
        [ref_polar[:, half - 1 :], ref_polar, ref_polar[:, :half]],
        axis=1,
    )

    corr = normxcorr2(target_polar, ref_tiled)
    corr = corr[:, angle_samples : 2 * angle_samples]

    # Suppress the radial border rows as in MATLAB, before both the integer
    # search and the zoom so the refinement sees the same map.
    if corr.shape[0] > 5:
        corr[4, :] = 0.0
    if corr.shape[0] > 2:
        corr[-2:, :] = 0.0

    # Columns of ``corr`` follow the angle: column c is c - 180 degrees.
    # Candidate integer angles stay inside the requested range.
    low = int(np.ceil(min_angle))
    high = int(np.floor(max_angle))
    full_circle = high - low + 1 >= angle_samples
    if full_circle:
        low, high = -180, 179
    elif low > high:
        low = high = int(round(0.5 * (min_angle + max_angle)))

    angles = np.arange(low, high + 1, dtype=np.int64)
    columns = (angles + 180) % angle_samples
    corr_search = corr[:, columns]

    y_peak, x_peak = _peak_max(corr_search)
    peak_angle = float(angles[x_peak])
    peak_column = int(columns[x_peak])

    # Refine on the full 360 degree map, padded circularly, so a local search
    # window uses the real neighbours of the peak instead of joining the two
    # ends of the window.
    pad = 3
    padded = np.concatenate([corr[:, -pad:], corr, corr[:, :pad]], axis=1)
    x_offset, _ = _zoom_peak_offset(
        padded,
        y_peak,
        peak_column + pad,
        half_window=3,
        zoom_factor=zoom_factor,
        signed=True,
    )
    refined = peak_angle + x_offset

    if full_circle:
        return float((refined + 180.0) % 360.0 - 180.0)
    return float(np.clip(refined, min_angle, max_angle))


def _align_rotation(
    target: FloatArray,
    ref: FloatArray,
    *,
    angle_range: tuple[float, float],
    method: str,
) -> Rotation:
    """
    Estimate per-frame rotation on cleaned arrays.

    Parameters
    ----------
    target : ndarray
        Frame-first ``(frames, rows, cols)`` stack of finite float images.
    ref : ndarray
        Finite 2D reference image with the same shape as the frames.
    angle_range : tuple of float
        Validated ``(min_angle, max_angle)`` search range in degrees.
    method : {'rotate', 'polar'}
        Lower-case, validated rotation method.

    Returns
    -------
    Rotation
        One entry per target frame.
    """
    angles = np.array(
        [
            (
                _rotation_corr(ref, target[idx], angle_range)
                if method == "rotate"
                else _polar_corr(ref, target[idx], angle_range)
            )
            for idx in range(target.shape[0])
        ],
        dtype=np.float64,
    )
    return Rotation(
        frame=np.arange(angles.size, dtype=np.intp),
        angle=np.asarray(angles, dtype=np.float64),
    )


def align_rot(
    img: Array,
    ref: Array,
    *,
    angle_range: tuple[float, float] | list[float] = (-180.0, 180.0),
    method: RotationMethod = "rotate",
) -> pd.DataFrame:
    """
    Estimate rotation angles between a reference and one or more targets.

    Parameters
    ----------
    img : ndarray
        2D target image or frame-first 3D stack ``(frames, rows, cols)``.
    ref : ndarray
        2D reference image.  Must have the same shape as the targets.
    angle_range : pair of float, default (-180.0, 180.0)
        Search range ``(min_angle, max_angle)`` in degrees.  ``'polar'``
        requires the range to lie within ``[-180, 180]``.
    method : {'rotate', 'polar'}, default 'rotate'
        Rotation estimation method.

    Returns
    -------
    pandas.DataFrame
        One row per frame with columns ``frame, angle`` (0-based
        frames and degrees).  ``angle`` is the rotation to apply to
        ``img`` to align it with ``ref``; it has the opposite sign to the
        rotation already applied to the frame.

    Raises
    ------
    ValueError
        If the image and reference shapes differ, the angle range is invalid,
        or ``'polar'`` is used with a range outside ``[-180, 180]``.

    Notes
    -----
    ``'rotate'`` rotates ``img`` across ``angle_range`` and takes the angle
    with the highest Pearson correlation, refined by cubic interpolation of the
    scan.  The scan step is 0.2 degrees when the range spans at most 20
    degrees, otherwise 0.5 degrees, so the default +/-180 degree range rotates
    each frame 721 times; narrow the range for speed.

    ``'polar'`` correlates polar transforms of both images on a 1 degree grid
    (with ``round(min(ref.shape) / 3)`` radial samples, at least 8) and refines
    the peak to sub-degree precision.  It is faster but less precise.

    Angles are clipped to +/-360 degrees.  ``'polar'`` returns a value inside
    the requested ``angle_range``; the default range reports in
    ``[-180, 180)``.
    """
    stack = _as_stack(img)
    reference = _as_image(ref)
    _require_same_shape(stack, reference)
    low, high = _validate_angle_range(angle_range)
    key = _method_key(method, {"rotate", "polar"})
    if key == "polar" and (low < -180.0 or high > 180.0):
        raise ValueError(
            "method='polar' supports angle_range within [-180, 180]; "
            "use method='rotate' for wider ranges"
        )
    result = _align_rotation(
        stack,
        reference,
        angle_range=(low, high),
        method=key,
    )
    return pd.DataFrame(result.as_dict())


def _align_movie(
    stack: FloatArray,
    ref: FloatArray,
    *,
    pixel_shift: float,
    sub_pix: bool,
    filt_cr: float,
    method: str,
    effective_shape: tuple[float, float],
) -> Translation:
    """
    Estimate movie drift on cleaned arrays.

    Parameters
    ----------
    stack : ndarray
        Frame-first ``(frames, rows, cols)`` stack of finite float images.
    ref : ndarray
        Finite 2D reference image; may be a crop.
    pixel_shift : float
        Validated local-search drift limit.
    sub_pix : bool
        Enable sub-pixel refinement for the spatial correlation branch.
    filt_cr : float
        Validated Gaussian sigma applied to the correlation maps.
    method : {'ncc', 'fft'}
        Lower-case, validated correlation method.
    effective_shape : tuple of float
        ``(rows, cols)`` reference corner used to express the displacements.

    Returns
    -------
    Translation
        One entry per frame, with displacements relative to ``ref``.
    """
    if method == "fft":
        x, y = _fft_shifts(stack, ref)
    else:
        x, y = _cross_corr_shifts(
            stack,
            ref,
            pixel_shift=pixel_shift,
            sub_pix=sub_pix,
            filt_cr=filt_cr,
            window_offset=1,
            effective_shape=effective_shape,
        )

    return Translation(
        frame=np.arange(x.size, dtype=np.intp),
        dx=np.asarray(x, dtype=np.float64),
        dy=np.asarray(y, dtype=np.float64),
    )


def align_movie(
    img: Array,
    ref: Array,
    *,
    ref_origin: tuple[float, float] | None = None,
    pixel_shift: float = 0.0,
    sub_pix: bool = True,
    filt_cr: float = 0.0,
    method: CorrelationMethod = "ncc",
) -> pd.DataFrame:
    """
    Estimate translational drift for a movie or image stack.

    Parameters
    ----------
    img : ndarray
        2D image or frame-first 3D stack ``(frames, rows, cols)``.
    ref : ndarray
        2D reference image: either a full frame or a crop of one.
    ref_origin : tuple of two floats, optional
        ``(x, y)`` top-left corner of ``ref`` in the full frame.  Only needed
        when ``ref`` is a crop; defaults to ``(0, 0)``.  Width and height come
        from ``ref.shape``.
    pixel_shift : float, default 0.0
        Maximum allowed local displacement.  Must be finite and non-negative.
        Not used for ``'fft'``.
    sub_pix : bool, default True
        Enable sub-pixel refinement for ``'ncc'``.
    filt_cr : float, default 0.0
        Gaussian sigma for smoothing the correlation map (spatial only).
    method : {'ncc', 'fft'}, default 'ncc'
        Correlation method.

    Returns
    -------
    pandas.DataFrame
        One row per frame with columns ``frame, dx, dy`` (0-based frames).
        ``dx``/``dy`` are displacement of the frame relative to the reference,
        in full-frame coordinates.

    Raises
    ------
    ValueError
        If ``ref_origin`` and ``ref.shape`` do not fit inside the frame, or
        ``'fft'`` is used with a reference that is not frame-sized.

    Notes
    -----
    Use ``align_movie`` to measure drift across a movie; :func:`align_trans` is
    the general per-frame routine (used, for example, on particle stacks).
    Both share the same correlation, sub-pixel and FFT behaviour; see the
    :func:`align_trans` Notes.  The differences are:

    - With ``pixel_shift > 0`` each frame is searched within
      +/-``round(pixel_shift)`` px of the previous frame's peak, as in MATLAB
      ``align_movie.m`` (``align_trans`` searches one pixel less).
    - ``filt_cr`` smooths each correlation map with a Gaussian of that sigma
      before the peak is located, so it also affects the sub-pixel estimate.
      Useful for noisy movies; ``0`` disables it.
    - ``'fft'`` ignores ``pixel_shift``, ``sub_pix`` and ``filt_cr`` and
      requires ``ref`` to have the same shape as the frames.
    """
    stack = _as_stack(img)
    if ref is None:
        raise ValueError("ref is required; pass a reference frame or a crop of one")
    reference = _as_image(ref)
    shift_limit = _validate_pixel_shift(pixel_shift)
    filter_sigma = _validate_filt_cr(filt_cr)
    key = _method_key(method, {"ncc", "fft"})

    frame_rows, frame_cols = stack.shape[1], stack.shape[2]
    x_origin, y_origin = _validate_ref_origin(ref_origin)
    ref_rows, ref_cols = reference.shape

    if (
        x_origin < 0
        or y_origin < 0
        or x_origin + ref_cols > frame_cols
        or y_origin + ref_rows > frame_rows
    ):
        raise ValueError("ref_origin and ref.shape must fit inside the image frame")

    if key == "fft" and reference.shape != (frame_rows, frame_cols):
        raise ValueError(
            "method='fft' requires ref to have the same shape as the image "
            f"frames, got ref {reference.shape} and frames "
            f"{(frame_rows, frame_cols)}"
        )

    result = _align_movie(
        stack,
        reference,
        pixel_shift=shift_limit,
        sub_pix=bool(sub_pix),
        filt_cr=filter_sigma,
        method=key,
        effective_shape=(y_origin + ref_rows, x_origin + ref_cols),
    )
    return pd.DataFrame(result.as_dict())


def _threshold_pair(
    stack: FloatArray,
    ref: FloatArray,
    threshold: float,
) -> tuple[FloatArray, FloatArray]:
    """Return the stack and reference to use for measuring the alignment.

    If ``threshold > 0``, return new arrays in which every value at or below
    ``threshold`` is set to 0 in both ``stack`` and ``ref``, so only the
    taller parts of the particles drive the correlation. Otherwise return
    ``stack`` and ``ref`` themselves, not copies.

    The inputs are never modified. ``align_iterate`` measures the shift and
    angle on the returned arrays, then applies them to the unthresholded
    stack.
    """
    if threshold <= 0.0:
        return stack, ref
    return (
        np.asarray(np.where(stack > threshold, stack, 0.0), dtype=np.float64),
        np.asarray(np.where(ref > threshold, ref, 0.0), dtype=np.float64),
    )


def _translate_stack(
    stack: FloatArray,
    x: FloatArray,
    y: FloatArray,
) -> FloatArray:
    """Apply MATLAB ``imtranslate(frame, [-x, -y])`` to every particle."""
    out = np.empty_like(stack, dtype=np.float64)
    for idx in range(stack.shape[0]):
        out[idx] = scipy_shift(
            stack[idx],
            shift=(-float(y[idx]), -float(x[idx])),
            order=1,
            mode="constant",
            cval=0.0,
            prefilter=False,
        )
    return np.asarray(out, dtype=np.float64)


def _rotate_stack(stack: FloatArray, angles: FloatArray) -> FloatArray:
    """Apply MATLAB ``imrotate`` using the same integer centre as construct."""
    out = np.empty_like(stack, dtype=np.float64)
    for idx in range(stack.shape[0]):
        out[idx] = _transform_particle_crop(
            stack[idx],
            angle_degrees=float(angles[idx]),
            shift_y=0.0,
            shift_x=0.0,
            quick=False,
        )
    return np.asarray(out, dtype=np.float64)


def _validate_iterations(value: int, name: str) -> int:
    """Validate an iteration count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    if int(value) < 0:
        raise ValueError(f"{name} must be non-negative")
    return int(value)


def align_iterate(
    img: Array,
    particle_images: Array,
    ref: Array,
    locs: pd.DataFrame,
    *,
    translation_iterations: int = 2,
    translation_method: CorrelationMethod = "ncc",
    max_translation: float = 5.0,
    rotation_iterations: int = 2,
    rotation_method: RotationMethod = "rotate",
    max_rotation: float = 10.0,
    threshold: float = 0.0,
    update_reference: bool = True,
) -> tuple[FloatArray, pd.DataFrame, FloatArray]:
    """
    Iteratively align particle crops to a reference.

    Each iteration estimates translation and/or rotation on the current
    particle stack, applies it, and rebuilds the crops from ``img``
    with the updated localisations.

    Parameters
    ----------
    img : ndarray
        Original image or frame-first stack ``(frames, rows, cols)`` used to
        rebuild the particle crops.
    particle_images : ndarray
        2D image or particle-first stack ``(particles, rows, cols)``.
    ref : ndarray
        2D reference image, with the same shape as the particle crops.
    locs : pandas.DataFrame
        Detector-style table with columns ``x``, ``y``, ``frame`` and
        optionally ``angle`` (degrees).  Coordinates and frame numbers are
        0-based.  Positive angles represent anticlockwise rotation, following
        MATLAB ``imrotate``; ``angle`` is the rotation applied to each crop.
    translation_iterations : int, default 2
        Number of translation passes.
    translation_method : {'ncc', 'fft'}, default 'ncc'
        Correlation method passed to the translation stage.
    max_translation : float, default 5.0
        Largest shift in pixels searched for each particle per translation
        pass with ``'ncc'`` (MATLAB ``Maxdrift``). Not used by ``'fft'``.
    rotation_iterations : int, default 2
        Number of rotation passes.
    rotation_method : {'rotate', 'polar'}, default 'rotate'
        Rotation method passed to the rotation stage.
    max_rotation : float, default 10.0
        Rotation search range is ``(-max_rotation, max_rotation)``.
    threshold : float, default 0.0
        Height threshold used for transform estimation.  A value of ``0``
        disables thresholding.  When positive, values at or below the
        threshold are treated as zero during estimation.  Transforms are
        applied to the unthresholded stack.
    update_reference : bool, default True
        Replace the reference with the mean aligned particle image after each
        pass.

    Returns
    -------
    stack : ndarray
        Aligned particle stack ``(particles, rows, cols)``.
    alignment : pandas.DataFrame
        One row per particle with columns ``x, y, frame, angle`` and the
        particle id as the index.
    ref : ndarray
        Final 2D reference image.

    Raises
    ------
    TypeError
        If ``locs`` is not a :class:`pandas.DataFrame`.
    ValueError
        If required columns are missing, shapes or row counts mismatch, or an
        argument is invalid.

    Notes
    -----
    The transforms are estimated with the private array-based stages
    (``_align_translation`` and ``_align_rotation``), not the public
    DataFrame-returning functions.
    """
    if not isinstance(locs, pd.DataFrame):
        raise TypeError("locs must be a pandas DataFrame with x, y and frame columns")

    missing = {"x", "y", "frame"} - set(locs.columns)
    if missing:
        raise ValueError(
            "locs is missing required columns: " + ", ".join(sorted(missing))
        )

    translation_count = _validate_iterations(
        translation_iterations, "translation_iterations"
    )
    rotation_count = _validate_iterations(rotation_iterations, "rotation_iterations")

    shift_limit = float(max_translation)
    if not np.isfinite(shift_limit) or shift_limit < 0.0:
        raise ValueError("max_translation must be finite and non-negative")

    angle_limit = float(max_rotation)
    if rotation_count > 0 and (not np.isfinite(angle_limit) or angle_limit <= 0.0):
        raise ValueError("max_rotation must be finite and positive")

    threshold_value = float(threshold)
    if not np.isfinite(threshold_value) or threshold_value < 0.0:
        raise ValueError("threshold must be finite and non-negative")

    trans_key = _method_key(translation_method, {"ncc", "fft"})
    rot_key = _method_key(rotation_method, {"rotate", "polar"})
    if rot_key == "polar" and angle_limit > 180.0:
        raise ValueError(
            "rotation_method='polar' supports max_rotation up to 180 degrees"
        )

    full_stack = _as_stack(img, name="img")
    stack = _as_stack(particle_images, name="particle_images")
    ref_current = _as_image(ref)
    if ref_current.shape != stack.shape[1:]:
        raise ValueError(
            "ref must have the same shape as the particle images, "
            f"got ref {ref_current.shape} and particles {stack.shape[1:]}"
        )
    if len(locs) != stack.shape[0]:
        raise ValueError("locs rows must match the particle images")

    x_current = locs["x"].to_numpy(dtype=np.float64)
    y_current = locs["y"].to_numpy(dtype=np.float64)
    frame_values = locs["frame"].to_numpy(dtype=np.float64)
    if not np.isfinite(x_current).all() or not np.isfinite(y_current).all():
        raise ValueError("locs x and y must be finite")
    if not np.isfinite(frame_values).all():
        raise ValueError("locs frame index must be finite")
    rounded_frame = np.rint(frame_values)
    if not np.array_equal(frame_values, rounded_frame):
        raise ValueError("locs frame index must be an integer")
    if np.any(frame_values < 0):
        raise ValueError("locs frame index must be non-negative")
    frame_index = rounded_frame.astype(np.intp)

    if "angle" in locs.columns:
        angle_current = np.nan_to_num(
            locs["angle"].to_numpy(dtype=np.float64),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    else:
        angle_current = np.zeros(len(locs), dtype=np.float64)

    stack = np.asarray(stack, dtype=np.float64).copy()
    x_current = x_current.copy()
    y_current = y_current.copy()
    angle_current = angle_current.copy()

    translation_done = 0
    rotation_done = 0
    while translation_done < translation_count or rotation_done < rotation_count:
        if translation_done < translation_count:
            translation_done += 1
            measure_stack, measure_ref = _threshold_pair(
                stack, ref_current, threshold_value
            )
            translation = _align_translation(
                measure_stack,
                measure_ref,
                pixel_shift=shift_limit,
                sub_pix=True,
                method=trans_key,
            )
            # The displacement is measured in the rotated crop frame.  Rotate
            # it back into the original image frame before updating x/y.
            theta = np.deg2rad(angle_current)
            cos_theta = np.cos(theta)
            sin_theta = np.sin(theta)
            dx_image = cos_theta * translation.dx - sin_theta * translation.dy
            dy_image = sin_theta * translation.dx + cos_theta * translation.dy

            stack = _translate_stack(stack, translation.dx, translation.dy)
            x_current = x_current + dx_image
            y_current = y_current + dy_image

        if rotation_done < rotation_count:
            rotation_done += 1
            measure_stack, measure_ref = _threshold_pair(
                stack, ref_current, threshold_value
            )
            rotation = _align_rotation(
                measure_stack,
                measure_ref,
                angle_range=(-angle_limit, angle_limit),
                method=rot_key,
            )
            stack = _rotate_stack(stack, rotation.angle)
            angle_current = angle_current + rotation.angle

        current_locs = pd.DataFrame(
            {
                "x": x_current,
                "y": y_current,
                "frame": frame_index.astype(np.float64),
                "angle": angle_current,
            },
            index=locs.index,
        )
        rebuilt = construct_particle_stack(full_stack, stack, current_locs)
        stack = _as_stack(rebuilt, name="construct_particle_stack result")

        if update_reference and stack.shape[0] > 0:
            ref_current = np.asarray(np.mean(stack, axis=0), dtype=np.float64)

    alignment = pd.DataFrame(
        {
            "x": x_current,
            "y": y_current,
            "frame": frame_index,
            "angle": angle_current,
        },
        index=locs.index.copy(),
    )
    return np.asarray(stack, dtype=np.float64), alignment, ref_current


align_iterate.__version__ = "0.1.0"  # type: ignore[attr-defined]
align_trans.__version__ = "0.1.0"  # type: ignore[attr-defined]
align_rot.__version__ = "0.1.0"  # type: ignore[attr-defined]
align_movie.__version__ = "0.1.0"  # type: ignore[attr-defined]
im_to_polar.__version__ = "0.1.0"  # type: ignore[attr-defined]

__all__ = [
    "ROTATION_COLUMNS",
    "TRANSLATION_COLUMNS",
    "Rotation",
    "Translation",
    "align_iterate",
    "align_movie",
    "align_rot",
    "align_trans",
    "im_to_polar",
]
