"""Sub-pixel feature localization for NanoLocz-compatible AFM workflows.

This module ports the localization branches of MATLAB ``localize.m`` from the
NanoLocz MATLAB Library.  It refines initial feature coordinates by
interpolation, two-dimensional Gaussian fitting, or spherical-cap fitting.

Methods
-------
``bilinear``, ``bicubic``, ``lanczos2``, ``lanczos3``
    Interpolate a 5x5 neighbourhood of a detection, find the maximum in the
    central part of the interpolated patch, and convert it back to the input
    image coordinates.  The interpolation kernels use the same
    pixel-centre mapping as MATLAB ``imresize`` for upsampling.
``gaussian``
    2-D Gaussian fit (MATLAB ``TwoDGaussFit``).  The reported ``sigma`` is the
    arithmetic mean ``(sigma_x + sigma_y) / 2`` in image pixels, matching the
    MATLAB column-10 quantity.
``sphere``
    Algebraic spherical-cap fit (MATLAB nested ``sumith_fit``).  ``radius`` is
    the fitted algebraic radius in MATLAB's mixed coordinate convention:
    lateral coordinates are in three-times-upsampled pixels and the vertical
    coordinate keeps the image height units.  It is therefore not a physical
    radius in nanometres unless the lateral and vertical units are calibrated.

Coordinates and data layout
---------------------------
All public coordinates are zero-based: ``x`` indexes image columns, ``y``
indexes image rows, and ``frame`` indexes a frame-first ``(N, H, W)`` stack.  A
2D image is treated as a one-frame stack.  ``locs`` is a detector-style
:class:`pandas.DataFrame` with ``x``, ``y`` and ``frame`` columns.  Extra
metadata columns are permitted but are not copied to the result.

Output
------
:func:`localize` returns a :class:`pandas.DataFrame` containing only the
columns computed by the selected method:

    bilinear, bicubic, lanczos2, lanczos3 -> x, y
    gaussian                             -> x, y, sigma, amplitude
    sphere                               -> x, y, radius

The input detection index and row order are preserved.  A detection that
cannot be localized (crop outside the image, flat crop, failed optimization or
ill-conditioned fit) is retained as a row with NaN in every computed column.
Input arrays and DataFrames are never modified.

Intentional MATLAB deviations
-----------------------------
- The public interface is zero-based, frame-first and DataFrame-based; the
  MATLAB indexing flags and fixed 12-column output matrix are not exposed.
  The fork's ``localize_matlab()`` wrapper, ``frame_axis`` argument and
  ``matlab_indexing`` option are not part of this module.
- ``cvcubic`` is not provided: it is not a method in MATLAB ``localize.m`` and
  used OpenCV in the fork implementation, which is not a core dependency of
  this package.
- Lanczos2 and Lanczos3 use true Lanczos kernels rather than cubic
  interpolation.
- Flat crops are treated as failed localizations (NaN) rather than returning
  an arbitrary first maximum.
- A failed Gaussian fit returns NaN instead of the initial parameter guess.
- Invalid frame indices raise rather than being clipped to a nearby frame.
- Sphere fits that are singular, ill-conditioned, or produce a negative
  radius radicand return NaN.

Authors
-------
- MATLAB ``localize.m``, ``TwoDGaussFit`` and ``sumith_fit``:
  George R. Heath (NanoLocz).
- Python port and refactor: Wang-1971 and pnanolocz contributors.

AI transparency
---------------
This refactor was developed with AI assistance and is intended for human
review and validation before release.  MATLAB golden-fixture validation is
tracked separately because the reference MATLAB files are not vendored in this
repository.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore  # stubs optional; suppress import-untyped
from scipy.optimize import OptimizeWarning, curve_fit

FloatArray = np.ndarray[Any, np.dtype[np.float64]]
IntArray = np.ndarray[Any, np.dtype[np.intp]]
Array = np.ndarray[Any, Any]

LocalizationMethod = Literal[
    "bilinear",
    "bicubic",
    "lanczos2",
    "lanczos3",
    "gaussian",
    "sphere",
]

_METHOD_KEYS = frozenset(
    {"bilinear", "bicubic", "lanczos2", "lanczos3", "gaussian", "sphere"}
)
_RESULT_COLUMNS: dict[str, tuple[str, ...]] = {
    "bilinear": ("x", "y"),
    "bicubic": ("x", "y"),
    "lanczos2": ("x", "y"),
    "lanczos3": ("x", "y"),
    "gaussian": ("x", "y", "sigma", "amplitude"),
    "sphere": ("x", "y", "radius"),
}
_INTERPOLATION_METHODS = frozenset({"bilinear", "bicubic", "lanczos2", "lanczos3"})
_INTERPOLATION_W = 3
_INTERPOLATION_SCALE = 10
_INTERPOLATION_CROP = slice(10, 40)
_GAUSSIAN_P0 = np.array([1.0, 0.0, 3.0, 0.0, 3.0], dtype=np.float64)
_GAUSSIAN_LB = np.array([0.05, -2.0, 0.5, -2.0, 0.5], dtype=np.float64)
_GAUSSIAN_UB = np.array([40.0, 2.0, 40.0, 2.0, 40.0], dtype=np.float64)
_SPHERE_SCALE = 3
_SPHERE_CONDITION_LIMIT = 1.0e12
_GAUSSIAN_CONDITION_LIMIT = 1.0e12


@dataclass(frozen=True, slots=True)
class InterpolationResult:
    """Refined coordinates from an interpolation localization stage."""

    x: FloatArray
    y: FloatArray


@dataclass(frozen=True, slots=True)
class GaussianResult:
    """Refined coordinates and parameters from a Gaussian fit stage."""

    x: FloatArray
    y: FloatArray
    sigma: FloatArray
    amplitude: FloatArray


@dataclass(frozen=True, slots=True)
class SphereResult:
    """Refined coordinates and radius from a spherical-cap fit stage."""

    x: FloatArray
    y: FloatArray
    radius: FloatArray


@dataclass(frozen=True, slots=True)
class GaussianFit:
    """Scalar Gaussian fit parameters in image-pixel coordinates."""

    amplitude: float
    x: float
    y: float
    sigma: float


@dataclass(frozen=True, slots=True)
class SphereFit:
    """Scalar algebraic sphere fit parameters in MATLAB coordinates."""

    x: float
    y: float
    z: float
    radius: float


def _as_stack(img: Array) -> FloatArray:
    """Return ``img`` as a mandatory frame-first float64 stack.

    Parameters
    ----------
    img : ndarray
        A 2D image or a frame-first 3D stack.

    Returns
    -------
    ndarray
        Frame-first stack with finite values.  Non-finite image pixels are
        replaced with zero, following the package image convention.

    Raises
    ------
    ValueError
        If ``img`` is not 2D or 3D, or has an empty spatial dimension.
    """
    arr = np.nan_to_num(
        np.asarray(img, dtype=np.float64),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    elif arr.ndim != 3:
        raise ValueError(f"img must be 2D or 3D, got shape {arr.shape}")
    if arr.shape[1] == 0 or arr.shape[2] == 0:
        raise ValueError("img spatial dimensions must be positive")
    return np.asarray(arr, dtype=np.float64)


def _column_values(locs: pd.DataFrame, name: str) -> FloatArray:
    """Return a named numeric column as float64 with a clear error."""
    try:
        return np.asarray(locs[name].to_numpy(dtype=np.float64), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"locs {name} values must be numeric") from exc


def _validate_locs(
    locs: pd.DataFrame,
    n_frames: int,
) -> tuple[FloatArray, FloatArray, IntArray, pd.Index]:
    """Validate a localization table and return numeric columns and index."""
    if not isinstance(locs, pd.DataFrame):
        raise TypeError("locs must be a pandas DataFrame with x, y and frame columns")

    missing = {"x", "y", "frame"} - set(locs.columns)
    if missing:
        raise ValueError(
            "locs is missing required columns: " + ", ".join(sorted(missing))
        )

    used_columns = locs.columns[locs.columns.isin(["x", "y", "frame"])]
    if not used_columns.is_unique:
        raise ValueError("locs x, y and frame columns must be unique")

    x = _column_values(locs, "x")
    y = _column_values(locs, "y")
    frame_values = _column_values(locs, "frame")

    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("locs x and y must be finite")
    if not np.isfinite(frame_values).all():
        raise ValueError("locs frame index must be finite")
    if not np.array_equal(frame_values, np.trunc(frame_values)):
        raise ValueError("locs frame index must be an integer")
    if np.any(frame_values < 0):
        raise ValueError("locs frame index must be non-negative")
    if np.any(frame_values >= n_frames):
        raise ValueError("locs frame index must be less than the number of frames")

    frame = np.asarray(frame_values, dtype=np.intp)
    return x, y, frame, locs.index.copy()


def _validate_pixperfeat(pixperfeat: float) -> float:
    """Validate the pixels-per-feature scale used by fitting windows."""
    try:
        value = float(pixperfeat)
    except (TypeError, ValueError) as exc:
        raise ValueError("pixperfeat must be a finite positive number") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("pixperfeat must be a finite positive number")
    return value


def _method_key(method: str) -> str:
    """Normalize and validate a localization method name."""
    key = str(method).strip().lower()
    if key not in _METHOD_KEYS:
        supported = ", ".join(repr(name) for name in sorted(_METHOD_KEYS))
        raise ValueError(f"method must be one of {supported}, got {method!r}")
    return key


def _matlab_round(value: float) -> int:
    """Round a scalar half away from zero, like MATLAB ``round``."""
    return int(np.sign(value) * np.floor(abs(value) + 0.5))


def _cubic_kernel(abs_x: FloatArray) -> FloatArray:
    """Return the Keys cubic convolution kernel used by MATLAB ``imresize``."""
    out = np.zeros_like(abs_x, dtype=np.float64)
    low = abs_x <= 1.0
    high = (abs_x > 1.0) & (abs_x <= 2.0)
    out[low] = (1.5 * abs_x[low] - 2.5) * abs_x[low] ** 2 + 1.0
    out[high] = ((-0.5 * abs_x[high] + 2.5) * abs_x[high] - 4.0) * abs_x[high] + 2.0
    return out


def _kernel(method: str, distance: FloatArray) -> FloatArray:
    """Evaluate the interpolation kernel for ``method`` at ``distance``."""
    abs_x = np.abs(distance)
    if method == "bilinear":
        return np.maximum(0.0, 1.0 - abs_x)
    if method == "bicubic":
        return _cubic_kernel(abs_x)
    if method in {"lanczos2", "lanczos3"}:
        radius = 2.0 if method == "lanczos2" else 3.0
        weights = np.sinc(abs_x) * np.sinc(abs_x / radius)
        return np.where(abs_x < radius, weights, 0.0)
    raise ValueError(f"unsupported interpolation method: {method!r}")


def _symmetric_indices(indices: IntArray, length: int) -> IntArray:
    """Map integer indices through a symmetric (edge-repeating) extension."""
    modulus = 2 * length
    wrapped = np.mod(indices, modulus)
    return np.where(wrapped < length, wrapped, modulus - 1 - wrapped)


def _weights_indices(
    in_length: int,
    out_length: int,
    scale: float,
    method: str,
) -> tuple[FloatArray, IntArray]:
    """Return normalized interpolation weights and 1-based input indices."""
    kernel_width = {
        "bilinear": 2,
        "bicubic": 4,
        "lanczos2": 4,
        "lanczos3": 6,
    }[method]
    half_width = kernel_width / 2.0
    out_coords = np.arange(1, out_length + 1, dtype=np.float64)
    in_coords = out_coords / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(in_coords - half_width).astype(np.intp)
    count = int(np.ceil(kernel_width)) + 2
    indices = left[:, np.newaxis] + np.arange(count, dtype=np.intp)[np.newaxis, :]
    distance = in_coords[:, np.newaxis] - indices
    weights = _kernel(method, distance)
    sums = np.sum(weights, axis=1, keepdims=True)
    weights = weights / sums
    return np.asarray(weights, dtype=np.float64), np.asarray(indices, dtype=np.intp)


def _resize_axis(
    data: FloatArray,
    scale: float,
    method: str,
    axis: int,
) -> FloatArray:
    """Resize one axis of a 2D patch with a MATLAB-compatible mapping."""
    in_length = int(data.shape[axis])
    out_length = int(np.ceil(in_length * scale))
    weights, indices = _weights_indices(in_length, out_length, scale, method)
    source = _symmetric_indices(indices - 1, in_length)
    moved = np.moveaxis(data, axis, 0)
    output = np.empty((out_length, *moved.shape[1:]), dtype=np.float64)
    for row in range(out_length):
        output[row] = np.tensordot(weights[row], moved[source[row]], axes=(0, 0))
    return np.asarray(np.moveaxis(output, 0, axis), dtype=np.float64)


def _resize_patch(patch: FloatArray, scale: float, method: str) -> FloatArray:
    """Resize a small localization patch with MATLAB-like upsampling."""
    rows = _resize_axis(np.asarray(patch, dtype=np.float64), scale, method, 0)
    return _resize_axis(rows, scale, method, 1)


def _peak_index(patch: FloatArray) -> tuple[int, int]:
    """Return the first maximum in MATLAB column-major order."""
    flat_index = int(np.argmax(np.asarray(patch, dtype=np.float64).ravel(order="F")))
    row, col = np.unravel_index(flat_index, patch.shape, order="F")
    return int(row), int(col)


def _interpolation_valid(
    x: int,
    y: int,
    rows: int,
    cols: int,
) -> bool:
    """Return MATLAB's interpolation crop conditions for a 5x5 window."""
    w = _INTERPOLATION_W
    return w - 1 <= y <= rows - w - 1 and w - 1 <= x <= cols - w - 1


def _fit_valid(x: int, y: int, rows: int, cols: int, w: int) -> bool:
    """Return MATLAB's Gaussian/sphere crop conditions for window ``w``."""
    return w + 1 <= y <= rows - w - 3 and w + 1 <= x <= cols - w - 3


def _is_flat(patch: FloatArray) -> bool:
    """Return whether a crop has no usable dynamic range."""
    finite = np.asarray(patch, dtype=np.float64)
    if not np.isfinite(finite).all():
        return True
    scale = max(1.0, float(np.max(np.abs(finite))))
    return bool(float(np.ptp(finite)) <= np.finfo(np.float64).eps * scale)


def _extract_patch(
    stack: FloatArray,
    frame: int,
    center_x: int,
    center_y: int,
    width: int,
) -> FloatArray:
    """Return the square ``(2*width-1)`` patch centred on rounded coordinates."""
    return np.asarray(
        stack[
            int(frame),
            center_y - width + 1 : center_y + width,
            center_x - width + 1 : center_x + width,
        ],
        dtype=np.float64,
    )


def _empty_result(method: str, index: pd.Index) -> pd.DataFrame:
    """Return an empty result table with the method-specific column schema."""
    return pd.DataFrame(
        {name: np.empty(0, dtype=np.float64) for name in _RESULT_COLUMNS[method]},
        index=index,
    )


def _localize_interpolation(
    stack: FloatArray,
    x: FloatArray,
    y: FloatArray,
    frame: IntArray,
    method: str,
) -> InterpolationResult:
    """Interpolate every detection and return refined coordinates."""
    count = int(x.size)
    out_x = np.full(count, np.nan, dtype=np.float64)
    out_y = np.full(count, np.nan, dtype=np.float64)
    rows, cols = stack.shape[1], stack.shape[2]

    for index in range(count):
        center_x = _matlab_round(float(x[index]))
        center_y = _matlab_round(float(y[index]))
        if not _interpolation_valid(center_x, center_y, rows, cols):
            continue
        patch = _extract_patch(
            stack,
            int(frame[index]),
            center_x,
            center_y,
            _INTERPOLATION_W,
        )
        if _is_flat(patch):
            continue
        resized = _resize_patch(patch, _INTERPOLATION_SCALE, method)
        central = resized[_INTERPOLATION_CROP, _INTERPOLATION_CROP]
        if not np.isfinite(central).all() or _is_flat(central):
            continue
        peak_y, peak_x = _peak_index(central)
        offset_x = ((peak_x + 1) - central.shape[1] / 2.0) / _INTERPOLATION_SCALE
        offset_y = ((peak_y + 1) - central.shape[0] / 2.0) / _INTERPOLATION_SCALE
        out_x[index] = center_x + offset_x
        out_y[index] = center_y + offset_y

    return InterpolationResult(out_x, out_y)


def _gaussian_model(
    coords: tuple[FloatArray, FloatArray],
    amplitude: float,
    x0: float,
    sigma_x: float,
    y0: float,
    sigma_y: float,
) -> FloatArray:
    """Evaluate the unrotated 2D Gaussian used by ``TwoDGaussFit``."""
    x_grid, y_grid = coords
    values = amplitude * np.exp(
        -(
            (x_grid - x0) ** 2 / (2.0 * sigma_x**2)
            + (y_grid - y0) ** 2 / (2.0 * sigma_y**2)
        )
    )
    return np.asarray(values.ravel(), dtype=np.float64)


def _gaussian_fit(patch: FloatArray) -> GaussianFit | None:
    """Fit the MATLAB ``TwoDGaussFit`` model on a square crop."""
    values = np.asarray(patch, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or values.shape[0] < 3:
        return None
    if not np.isfinite(values).all():
        return None
    offset = float(np.min(values))
    centered = values - offset
    if _is_flat(centered):
        return None

    half = values.shape[0] // 2
    grid = np.arange(-half, half + 1, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(grid, grid)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            popt, pcov, _infodict, _mesg, ier = curve_fit(
                _gaussian_model,
                (x_grid, y_grid),
                centered.ravel(),
                p0=_GAUSSIAN_P0,
                bounds=(_GAUSSIAN_LB, _GAUSSIAN_UB),
                maxfev=10000,
                full_output=True,
                check_finite=True,
            )  # type: ignore[call-overload]
    except (OptimizeWarning, RuntimeError, np.linalg.LinAlgError):
        return None

    if ier not in (1, 2, 3, 4) or not np.isfinite(popt).all():
        return None
    at_lower = np.isclose(popt, _GAUSSIAN_LB, rtol=1.0e-6, atol=1.0e-8)
    at_upper = np.isclose(popt, _GAUSSIAN_UB, rtol=1.0e-6, atol=1.0e-8)
    if np.any(at_lower) or np.any(at_upper):
        return None
    if not np.isfinite(pcov).all() or np.linalg.matrix_rank(pcov) < 5:
        return None
    covariance_condition = np.linalg.cond(pcov)
    if (
        not np.isfinite(covariance_condition)
        or covariance_condition > _GAUSSIAN_CONDITION_LIMIT
    ):
        return None

    amplitude = float(popt[0])
    x0 = float(popt[1])
    sigma_x = float(popt[2])
    y0 = float(popt[3])
    sigma_y = float(popt[4])
    sigma = 0.5 * (sigma_x + sigma_y)
    if not np.isfinite([amplitude, x0, sigma, y0, sigma_y, sigma_x]).all():
        return None
    if amplitude <= 0.0 or sigma <= 0.0:
        return None
    return GaussianFit(amplitude=amplitude, x=x0, y=y0, sigma=sigma)


def _localize_gaussian(
    stack: FloatArray,
    x: FloatArray,
    y: FloatArray,
    frame: IntArray,
    pixperfeat: float,
) -> GaussianResult:
    """Run the Gaussian localization branch over every detection."""
    count = int(x.size)
    out_x = np.full(count, np.nan, dtype=np.float64)
    out_y = np.full(count, np.nan, dtype=np.float64)
    sigma = np.full(count, np.nan, dtype=np.float64)
    amplitude = np.full(count, np.nan, dtype=np.float64)
    rows, cols = stack.shape[1], stack.shape[2]
    width = 2 if pixperfeat < 0.75 else 3

    for index in range(count):
        center_x = _matlab_round(float(x[index]))
        center_y = _matlab_round(float(y[index]))
        if not _fit_valid(center_x, center_y, rows, cols, width):
            continue
        patch = _extract_patch(
            stack,
            int(frame[index]),
            center_x,
            center_y,
            width,
        )
        fit = _gaussian_fit(patch)
        if fit is None:
            continue
        out_x[index] = center_x + fit.x
        out_y[index] = center_y + fit.y
        sigma[index] = fit.sigma
        amplitude[index] = fit.amplitude

    return GaussianResult(out_x, out_y, sigma, amplitude)


def _sphere_fit(
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
) -> SphereFit | None:
    """Fit the MATLAB nested ``sumith_fit`` algebraic sphere."""
    xs = np.asarray(x, dtype=np.float64).ravel()
    ys = np.asarray(y, dtype=np.float64).ravel()
    zs = np.asarray(z, dtype=np.float64).ravel()
    if xs.size != ys.size or xs.size != zs.size:
        return None
    if xs.size < 4 or not (
        np.isfinite(xs).all() and np.isfinite(ys).all() and np.isfinite(zs).all()
    ):
        return None

    n = float(xs.size)
    s_x = float(np.sum(xs))
    s_y = float(np.sum(ys))
    s_z = float(np.sum(zs))
    s_xx = float(np.sum(xs * xs))
    s_yy = float(np.sum(ys * ys))
    s_zz = float(np.sum(zs * zs))
    s_xy = float(np.sum(xs * ys))
    s_xz = float(np.sum(xs * zs))
    s_yz = float(np.sum(ys * zs))
    s_xxx = float(np.sum(xs * xs * xs))
    s_yyy = float(np.sum(ys * ys * ys))
    s_zzz = float(np.sum(zs * zs * zs))
    s_xyy = float(np.sum(xs * ys * ys))
    s_xzz = float(np.sum(xs * zs * zs))
    s_xxy = float(np.sum(xs * xs * ys))
    s_xxz = float(np.sum(xs * xs * zs))
    s_yyz = float(np.sum(ys * ys * zs))
    s_yzz = float(np.sum(ys * zs * zs))

    a1 = s_xx + s_yy + s_zz
    a = 2.0 * s_x * s_x - 2.0 * n * s_xx
    b = 2.0 * s_x * s_y - 2.0 * n * s_xy
    c = 2.0 * s_x * s_z - 2.0 * n * s_xz
    d = -n * (s_xxx + s_xyy + s_xzz) + a1 * s_x
    f = 2.0 * s_y * s_y - 2.0 * n * s_yy
    g = 2.0 * s_y * s_z - 2.0 * n * s_yz
    h = -n * (s_xxy + s_yyy + s_yzz) + a1 * s_y
    l_zz = 2.0 * s_z * s_z - 2.0 * n * s_zz
    m = -n * (s_xxz + s_yyz + s_zzz) + a1 * s_z

    matrix = np.array([[a, b, c], [b, f, g], [c, g, l_zz]], dtype=np.float64)
    rhs = np.array([d, h, m], dtype=np.float64)
    if not np.isfinite(matrix).all() or not np.isfinite(rhs).all():
        return None
    condition = np.linalg.cond(matrix)
    if not np.isfinite(condition) or condition > _SPHERE_CONDITION_LIMIT:
        return None
    try:
        xc, yc, zc = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:
        return None

    radicand = (
        xc * xc + yc * yc + zc * zc + (a1 - 2.0 * (xc * s_x + yc * s_y + zc * s_z)) / n
    )
    if not np.isfinite(radicand) or radicand < 0.0:
        return None
    radius = float(np.sqrt(radicand))
    fit = SphereFit(x=float(xc), y=float(yc), z=float(zc), radius=radius)
    if not np.isfinite([fit.x, fit.y, fit.z, fit.radius]).all():
        return None
    return fit


def _localize_sphere(
    stack: FloatArray,
    x: FloatArray,
    y: FloatArray,
    frame: IntArray,
    pixperfeat: float,
) -> SphereResult:
    """Run the spherical-cap localization branch over every detection."""
    count = int(x.size)
    out_x = np.full(count, np.nan, dtype=np.float64)
    out_y = np.full(count, np.nan, dtype=np.float64)
    radius = np.full(count, np.nan, dtype=np.float64)
    rows, cols = stack.shape[1], stack.shape[2]
    if pixperfeat < 0.5:
        width = 2
        const = 5.0
    else:
        width = 3
        const = 8.0

    for index in range(count):
        center_x = _matlab_round(float(x[index]))
        center_y = _matlab_round(float(y[index]))
        if not _fit_valid(center_x, center_y, rows, cols, width):
            continue
        patch = _extract_patch(
            stack,
            int(frame[index]),
            center_x,
            center_y,
            width,
        )
        if not np.isfinite(patch).all():
            continue
        upsampled = _resize_patch(patch, _SPHERE_SCALE, "bicubic")
        rr, cc = np.indices(upsampled.shape)
        fit = _sphere_fit(
            cc.ravel().astype(np.float64) + 1.0,
            rr.ravel().astype(np.float64) + 1.0,
            upsampled.ravel(),
        )
        if fit is None:
            continue
        out_x[index] = center_x + (fit.x - const) / _SPHERE_SCALE
        out_y[index] = center_y + (fit.y - const) / _SPHERE_SCALE
        radius[index] = fit.radius

    return SphereResult(out_x, out_y, radius)


def localize(
    img: Array,
    locs: pd.DataFrame,
    method: LocalizationMethod | str = "bicubic",
    pixperfeat: float = 1.0,
) -> pd.DataFrame:
    """
    Refine feature coordinates to sub-pixel accuracy.

    Parameters
    ----------
    img : ndarray
        A 2D image ``(H, W)`` or a frame-first 3D stack ``(N, H, W)``.
        Non-finite pixels are replaced with zero.
    locs : pandas.DataFrame
        Detection table with column names ``x``, ``y`` and ``frame``.
        Coordinates and frame numbers are 0-based.  Extra columns are ignored.
    method : str, default 'bicubic'
        One of ``'bilinear'``, ``'bicubic'``, ``'lanczos2'``, ``'lanczos3'``,
        ``'gaussian'``, or ``'sphere'``.  Values are matched
        case-insensitively.
    pixperfeat : float, default 1.0
        Estimated pixels per feature.  It selects the fitting window for the
        Gaussian and sphere methods; interpolation methods do not use it.

    Returns
    -------
    pandas.DataFrame
        One row per input detection, in the original order and with the
        original index.  Columns for the selected method are:

        - ``bilinear``, ``bicubic``, ``lanczos2``, ``lanczos3``: ``x, y``
        - ``gaussian``: ``x, y, sigma, amplitude``
        - ``sphere``: ``x, y, radius``

        All computed columns are ``float64``.  A failed individual
        localization is retained as a row containing NaN in every computed
        column.

    Raises
    ------
    TypeError
        If ``locs`` is not a pandas DataFrame.
    ValueError
        If the image rank or spatial dimensions are invalid, required
        detection columns are missing or duplicated, coordinates are
        non-finite, frame indices are non-integer, negative or out of range,
        the method is unsupported, or ``pixperfeat`` is not finite and
        positive.

    Notes
    -----
    Interpolation methods follow the MATLAB ``localize.m`` pipeline: round the
    detection to an integer centre, crop a 5x5 patch, upsample by ten with the
    named kernel, locate the first maximum in the central 30x30 region in
    column-major order, and convert the peak offset back to image pixels.

    Gaussian localization fits the unrotated model
    ``amplitude * exp(-((x-x0)^2/(2*sigma_x^2) + (y-y0)^2/(2*sigma_y^2)))``
    to the minimum-subtracted crop and reports
    ``sigma = (sigma_x + sigma_y) / 2``.  A fit with non-finite parameters,
    a non-successful optimizer status, an active bound, or a singular
    covariance is reported as NaN.

    Sphere localization fits the MATLAB nested ``sumith_fit`` algebraic model
    to a bicubic-upsampled patch.  The reported ``radius`` uses MATLAB's mixed
    coordinate convention (upsampled lateral pixels and raw image height
    units); it is not a physical radius in nanometres without unit
    calibration.

    This implementation validates inputs before computation.  Input arrays and
    DataFrames are not modified.
    """
    stack = _as_stack(img)
    method_key = _method_key(method)
    pixperfeat_value = _validate_pixperfeat(pixperfeat)
    x, y, frame, index = _validate_locs(locs, stack.shape[0])

    if x.size == 0:
        return _empty_result(method_key, index)

    if method_key in _INTERPOLATION_METHODS:
        interpolation = _localize_interpolation(stack, x, y, frame, method_key)
        result = pd.DataFrame(
            {"x": interpolation.x, "y": interpolation.y},
            index=index,
        )
    elif method_key == "gaussian":
        gaussian = _localize_gaussian(stack, x, y, frame, pixperfeat_value)
        result = pd.DataFrame(
            {
                "x": gaussian.x,
                "y": gaussian.y,
                "sigma": gaussian.sigma,
                "amplitude": gaussian.amplitude,
            },
            index=index,
        )
    else:
        sphere = _localize_sphere(stack, x, y, frame, pixperfeat_value)
        result = pd.DataFrame(
            {
                "x": sphere.x,
                "y": sphere.y,
                "radius": sphere.radius,
            },
            index=index,
        )

    return result


localize.__version__ = "0.1.0"  # type: ignore[attr-defined]

__all__ = ["localize"]
