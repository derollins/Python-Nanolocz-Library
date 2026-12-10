"""
Spatial Gaussian filters for AFM images and image stacks.

This module implements the Gaussian and -Gaussian filters used by the NanoLocz
localization workflow. It is a Python port of the Gaussian branches of MATLAB
``filter_movie.m`` from the NanoLocz MATLAB Library:
    https://github.com/George-R-Heath/NanoLocz-Matlab-Library

The public dispatcher :func:`apply_filter` selects a filter by name. The
individual functions :func:`gaussian` and :func:`subtract_gaussian` can also be
called directly and composed by the caller.

Available filters
-----------------
- ``gaussian``: spatial Gaussian smoothing. ``sigma`` is the standard deviation
  in pixels.
- ``subtract_gaussian``: subtract the Gaussian-smoothed image from the original
  image (the NanoLocz ``-Gaussian`` high-pass filter).

MATLAB alignment
----------------
The MATLAB reference uses ``imgaussfilt`` with its default ``FilterSize`` of
``2*ceil(2*sigma)+1`` and default ``'replicate'`` padding. This module uses
``scipy.ndimage.gaussian_filter`` with an explicit ``truncate`` value so that
the kernel support matches MATLAB, and ``mode='nearest'`` for replicate
padding. Stacks are filtered frame by frame along the two spatial axes only; no
smoothing is performed across the frame axis.

Unlike MATLAB, which silently skips filters with a non-positive strength,
pnanolocz treats ``sigma == 0`` as "off" (a no-op copy) and raises
``ValueError`` for negative or non-finite ``sigma`` values. Integer inputs are
promoted to ``float64`` and are not saturated, so ``subtract_gaussian`` keeps
its negative lobe.

Authors
-------
pnanolocz contributors

AI transparency
---------------
This module was developed with AI assistance and reviewed and tested by the
contributor.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

FloatArray = np.ndarray[Any, np.dtype[np.float64]]


def _validate_sigma(sigma: float) -> float:
    """
    Validate a Gaussian standard deviation.

    Parameters
    ----------
    sigma : float
        Standard deviation in pixels.

    Returns
    -------
    float
        The validated standard deviation.

    Raises
    ------
    ValueError
        If ``sigma`` is not a finite, non-negative number.
    """
    try:
        value = float(sigma)
    except (TypeError, ValueError) as exc:
        raise ValueError("sigma must be a finite non-negative number") from exc

    if not np.isfinite(value):
        raise ValueError("sigma must be finite")
    if value < 0.0:
        raise ValueError("sigma must be non-negative")
    return value


def _as_float_array(img: FloatArray) -> FloatArray:
    """
    Return an image or stack as a float64 array with a supported shape.

    Parameters
    ----------
    img : ndarray
        Input image ``(H, W)`` or frame-first stack ``(N, H, W)``.

    Returns
    -------
    ndarray
        A float64 array with the same shape as ``img``.

    Raises
    ------
    ValueError
        If ``img`` is not a 2D image or a frame-first 3D stack.
    """
    arr = np.asarray(img, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError("img must be a 2D image or a frame-first 3D stack")
    return arr


def _gaussian_smooth(arr: FloatArray, sigma: float) -> FloatArray:
    """
    Smooth a validated float array with a MATLAB-sized Gaussian kernel.

    Parameters
    ----------
    arr : ndarray
        Float64 image ``(H, W)`` or frame-first stack ``(N, H, W)``.
    sigma : float
        Validated, finite, non-negative standard deviation in pixels.

    Returns
    -------
    ndarray
        Smoothed array with the same shape as ``arr``.

    Raises
    ------
    ValueError
        If ``sigma`` is too large to form a Gaussian kernel.
    """
    if sigma == 0.0 or arr.size == 0:
        return arr.copy()

    try:
        radius = int(np.ceil(2.0 * sigma))
    except (OverflowError, ValueError) as exc:
        raise ValueError("sigma is too large for a Gaussian kernel") from exc

    truncate = radius / sigma
    if not np.isfinite(truncate):
        # The Gaussian is narrower than the floating-point spacing, so it is
        # numerically a delta function.
        return arr.copy()

    if arr.ndim == 2:
        smoothed = gaussian_filter(
            arr,
            sigma=sigma,
            mode="nearest",
            truncate=truncate,
        )
    else:
        smoothed = gaussian_filter(
            arr,
            sigma=(0.0, sigma, sigma),
            mode="nearest",
            truncate=truncate,
        )

    return np.asarray(smoothed, dtype=np.float64)


def gaussian(img: FloatArray, sigma: float) -> FloatArray:
    """
    Apply a MATLAB-compatible spatial Gaussian filter.

    The filter uses a Gaussian kernel with standard deviation ``sigma`` in
    pixels, a support radius of ``ceil(2*sigma)`` and replicate padding,
    matching the MATLAB ``imgaussfilt`` defaults used by NanoLocz
    ``filter_movie.m``.

    Parameters
    ----------
    img : ndarray
        Input image ``(H, W)`` or frame-first stack ``(N, H, W)``. Integer
        inputs are converted to ``float64``.
    sigma : float
        Standard deviation of the Gaussian in pixels. A value of ``0``
        disables the filter and returns a copy of ``img``.

    Returns
    -------
    ndarray
        Filtered array with the same shape as ``img`` and dtype ``float64``.

    Raises
    ------
    ValueError
        If ``img`` is not 2D or 3D, or if ``sigma`` is negative or non-finite.

    Notes
    -----
    MATLAB ``imgaussfilt`` uses the default ``FilterSize`` of
    ``2*ceil(2*sigma)+1`` and ``'replicate'`` padding. SciPy's default
    ``truncate`` and padding are different, so both are set explicitly here.
    """
    sigma = _validate_sigma(sigma)
    arr = _as_float_array(img)
    return _gaussian_smooth(arr, sigma)


def subtract_gaussian(img: FloatArray, sigma: float) -> FloatArray:
    """
    Subtract a Gaussian-smoothed image from the original image.

    This is the NanoLocz ``-Gaussian`` high-pass filter. For ``sigma > 0`` the
    result is ``img - gaussian(img, sigma)``; no absolute value is applied.
    A value of ``0`` disables the filter and returns a copy of ``img``,
    matching the ``strength > 0`` gate in MATLAB ``filter_movie.m``.

    Parameters
    ----------
    img : ndarray
        Input image ``(H, W)`` or frame-first stack ``(N, H, W)``. Integer
        inputs are converted to ``float64``.
    sigma : float
        Standard deviation of the Gaussian in pixels. A value of ``0``
        disables the filter and returns a copy of ``img``.

    Returns
    -------
    ndarray
        High-pass filtered array with the same shape as ``img`` and dtype
        ``float64``.

    Raises
    ------
    ValueError
        If ``img`` is not 2D or 3D, or if ``sigma`` is negative or non-finite.

    Notes
    -----
    The output is not clipped and is not converted to an absolute value, so
    negative values are expected around peaks. A constant image produces a
    near-zero output.
    """
    sigma = _validate_sigma(sigma)
    arr = _as_float_array(img)
    if sigma == 0.0 or arr.size == 0:
        return arr.copy()
    return np.asarray(arr - _gaussian_smooth(arr, sigma), dtype=np.float64)


_METHODS: dict[str, Callable[[FloatArray, float], FloatArray]] = {
    "gaussian": gaussian,
    "subtract_gaussian": subtract_gaussian,
}


def apply_filter(img: FloatArray, method: str, strength: float) -> FloatArray:
    """
    Apply a named spatial filter to an image or frame-first stack.

    This is the unified front-end for the filters in this module. The method
    names are case-sensitive and use ``snake_case`` so that no MATLAB-style
    aliases are required.

    Parameters
    ----------
    img : ndarray
        Input image ``(H, W)`` or frame-first stack ``(N, H, W)``. Integer
        inputs are converted to ``float64``.
    method : {"gaussian", "subtract_gaussian"}
        Filter to apply. ``"gaussian"`` performs smoothing;
        ``"subtract_gaussian"`` subtracts the smoothed image from the input.
    strength : float
        Filter strength. For both current methods this is the Gaussian
        standard deviation in pixels. A value of ``0`` disables the filter.

    Returns
    -------
    ndarray
        Filtered array with the same shape as ``img`` and dtype ``float64``.

    Raises
    ------
    TypeError
        If ``method`` is not a string.
    ValueError
        If ``method`` is unknown, ``img`` is not 2D or 3D, or ``strength`` is
        negative or non-finite.

    See Also
    --------
    gaussian : Spatial Gaussian smoothing.
    subtract_gaussian : Gaussian high-pass filter.

    Examples
    --------
    >>> from pnanolocz.filter import apply_filter
    >>> smoothed = apply_filter(img, "gaussian", 1.0)
    >>> sharpened = apply_filter(img, "subtract_gaussian", 3.0)
    """
    if not isinstance(method, str):
        raise TypeError("method must be a string")

    try:
        func = _METHODS[method]
    except KeyError as exc:
        valid = ", ".join(sorted(_METHODS))
        raise ValueError(
            f"Unknown filter method {method!r}; expected one of: {valid}"
        ) from exc

    return func(img, strength)


gaussian.__version__ = "0.1.0"  # type: ignore[attr-defined]
subtract_gaussian.__version__ = "0.1.0"  # type: ignore[attr-defined]
apply_filter.__version__ = "0.1.0"  # type: ignore[attr-defined]


__all__ = ["apply_filter", "gaussian", "subtract_gaussian"]
