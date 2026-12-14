"""Core scaffolding for NanoLocz-compatible sub-pixel localization.

This module establishes the public localization contract shared by the
method-specific implementations: input validation, coordinate geometry,
patch extraction, method/schema metadata and frozen result records.

Coordinates are zero-based: ``x`` indexes image columns, ``y`` indexes image
rows, and ``frame`` indexes a frame-first ``(N, H, W)`` stack.  A 2D image is
treated as a one-frame stack.  ``locs`` is a detector-style
:class:`pandas.DataFrame` with ``x``, ``y`` and ``frame`` columns.

The numerical localization branches (interpolation, Gaussian fitting and
spherical-cap fitting) are added by the follow-up stacked PR.  Until then,
``localize`` exposes the validated public contract and returns typed empty
result tables; valid non-empty detections raise :class:`NotImplementedError`.

Authors
-------
- MATLAB ``localize.m``, ``TwoDGaussFit`` and ``sumith_fit``:
  George R. Heath (NanoLocz).
- Python port and refactor: Wang-1971 and pnanolocz contributors.

AI transparency
---------------
This refactor was developed with AI assistance and is intended for human
review and validation before release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore  # stubs optional; suppress import-untyped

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


def localize(
    img: Array,
    locs: pd.DataFrame,
    method: LocalizationMethod | str = "bicubic",
    pixperfeat: float = 1.0,
) -> pd.DataFrame:
    """
    Validate localization inputs and return a typed result table.

    This core entry point validates the image, detection table, method name and
    ``pixperfeat`` scale, and preserves the detection index.  The numerical
    method implementations are added by the follow-up stacked PR; valid
    non-empty detections raise :class:`NotImplementedError` in this core
    stage.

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
        An empty table with the method-specific column schema and the input
        index when no detections are present.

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
    NotImplementedError
        If valid non-empty detections are supplied; the numerical method
        branches are added by the follow-up stacked PR.

    Notes
    -----
    Input arrays and DataFrames are not modified.  The public API is
    zero-based and frame-first; MATLAB indexing flags and the fixed 12-column
    output matrix are intentionally not exposed.
    """
    stack = _as_stack(img)
    method_key = _method_key(method)
    _validate_pixperfeat(pixperfeat)
    x, _y, _frame, index = _validate_locs(locs, stack.shape[0])

    if x.size == 0:
        return _empty_result(method_key, index)
    raise NotImplementedError(
        "localization method implementations are added by the follow-up stacked PR"
    )


localize.__version__ = "0.1.0"  # type: ignore[attr-defined]

__all__ = ["localize"]
