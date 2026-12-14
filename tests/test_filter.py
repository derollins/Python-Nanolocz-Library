"""Tests for the filter module."""

import numpy as np
import pytest
from scipy.ndimage import convolve1d

from pnanolocz.filter import apply_filter, gaussian, subtract_gaussian


def _gaussian_kernel(sigma: float) -> np.ndarray:
    """Return the MATLAB-sized 1D Gaussian kernel for ``sigma``."""
    radius = int(np.ceil(2.0 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-(offsets**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def _replicate_gaussian_reference(img: np.ndarray, sigma: float) -> np.ndarray:
    """Return a reference Gaussian using explicit replicate padding."""
    radius = int(np.ceil(2.0 * sigma))
    kernel = _gaussian_kernel(sigma)
    padded = np.pad(img, radius, mode="edge")
    smoothed = convolve1d(
        convolve1d(padded, kernel, axis=0, mode="constant"),
        kernel,
        axis=1,
        mode="constant",
    )
    return smoothed[radius:-radius, radius:-radius]


def test_gaussian_preserves_constant_image():
    """A Gaussian filter preserves a constant image under replicate padding."""
    img = np.full((17, 19), 3.5, dtype=np.float64)

    out = gaussian(img, 1.2)

    assert out.shape == img.shape
    np.testing.assert_allclose(out, img, rtol=0.0, atol=1e-12)


def test_subtract_gaussian_constant_image_is_zero():
    """The -Gaussian filter removes a constant background."""
    img = np.full((17, 19), 3.5, dtype=np.float64)

    out = subtract_gaussian(img, 1.2)

    assert out.shape == img.shape
    np.testing.assert_allclose(out, 0.0, rtol=0.0, atol=1e-12)


def test_gaussian_impulse_is_symmetric_and_normalised():
    """A centred impulse produces a symmetric kernel with unit sum."""
    img = np.zeros((31, 31), dtype=np.float64)
    img[15, 15] = 1.0

    out = gaussian(img, 1.2)

    np.testing.assert_allclose(out, out[::-1, :], rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(out, out[:, ::-1], rtol=0.0, atol=1e-15)
    assert out.min() >= 0.0
    assert out.sum() == pytest.approx(1.0, abs=1e-12)


def test_subtract_gaussian_impulse_has_negative_lobe_and_zero_sum():
    """The -Gaussian impulse response keeps its negative lobe and sums to zero."""
    img = np.zeros((31, 31), dtype=np.float64)
    img[15, 15] = 1.0

    out = subtract_gaussian(img, 1.2)

    assert out.min() < 0.0
    assert out.sum() == pytest.approx(0.0, abs=1e-12)


def test_gaussian_matches_explicit_replicate_convolution():
    """Gaussian smoothing matches an explicit MATLAB-sized edge-padded kernel."""
    rng = np.random.default_rng(0)
    img = rng.normal(size=(9, 13))

    out = gaussian(img, 1.2)
    reference = _replicate_gaussian_reference(img, 1.2)

    np.testing.assert_allclose(out, reference, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(
    ("sigma", "radius"),
    [(0.2, 1), (0.5, 1), (1.0, 2), (1.2, 3), (2.5, 5)],
)
def test_gaussian_kernel_size_matches_matlab(sigma, radius):
    """The impulse response has the MATLAB ``2*ceil(2*sigma)+1`` support."""
    img = np.zeros((31, 31), dtype=np.float64)
    img[15, 15] = 1.0

    out = gaussian(img, sigma)
    nonzero = np.argwhere(out != 0.0)

    assert nonzero.min(axis=0).tolist() == [15 - radius, 15 - radius]
    assert nonzero.max(axis=0).tolist() == [15 + radius, 15 + radius]


def test_gaussian_3d_matches_each_frame():
    """3D Gaussian filtering is independent for every frame."""
    rng = np.random.default_rng(1)
    stack = rng.normal(size=(3, 9, 11))

    out = gaussian(stack, 1.2)
    expected = np.stack([gaussian(frame, 1.2) for frame in stack])

    np.testing.assert_array_equal(out, expected)


def test_subtract_gaussian_3d_matches_each_frame():
    """3D -Gaussian filtering is independent for every frame."""
    rng = np.random.default_rng(2)
    stack = rng.normal(size=(3, 9, 11))

    out = subtract_gaussian(stack, 1.2)
    expected = np.stack([subtract_gaussian(frame, 1.2) for frame in stack])

    np.testing.assert_array_equal(out, expected)


def test_gaussian_does_not_mix_frames():
    """An impulse in one frame does not leak into another frame."""
    stack = np.zeros((2, 15, 15), dtype=np.float64)
    stack[0, 7, 7] = 1.0

    out = gaussian(stack, 1.2)

    np.testing.assert_array_equal(out[1], 0.0)


@pytest.mark.parametrize("shape", [(7, 5), (5, 7), (9, 11), (3, 7, 5), (2, 5, 7)])
def test_filters_preserve_shape(shape):
    """Filters preserve 2D and 3D input shapes."""
    img = np.ones(shape, dtype=np.float64)

    assert gaussian(img, 1.0).shape == shape
    assert subtract_gaussian(img, 1.0).shape == shape
    assert apply_filter(img, "gaussian", 1.0).shape == shape


def test_gaussian_handles_single_pixel_image():
    """A 1x1 image is unchanged by replicate-padded Gaussian smoothing."""
    img = np.array([[5.0]], dtype=np.float64)

    out = gaussian(img, 2.0)

    np.testing.assert_allclose(out, img, rtol=0.0, atol=1e-14)


def test_filters_handle_empty_stack():
    """An empty frame-first stack keeps its shape."""
    stack = np.empty((0, 8, 8), dtype=np.float64)

    assert gaussian(stack, 1.0).shape == (0, 8, 8)
    assert subtract_gaussian(stack, 1.0).shape == (0, 8, 8)


@pytest.mark.parametrize("dtype", [np.float32, np.int16, np.uint16])
def test_filter_output_is_float64(dtype):
    """Integer and single-precision inputs are promoted to float64."""
    img = np.arange(35, dtype=dtype).reshape(5, 7)

    out = gaussian(img, 1.0)

    assert out.dtype == np.float64
    assert out.shape == img.shape


def test_subtract_gaussian_keeps_negative_values_for_integer_input():
    """Integer input is promoted rather than saturated, so negatives survive."""
    img = np.arange(35, dtype=np.int16).reshape(5, 7)

    out = subtract_gaussian(img, 1.0)

    assert out.dtype == np.float64
    assert out.min() < 0.0


@pytest.mark.parametrize("func", [gaussian, subtract_gaussian])
def test_filter_does_not_modify_input(func):
    """Filters do not mutate the caller-owned array."""
    rng = np.random.default_rng(3)
    img = rng.normal(size=(7, 9))
    before = img.copy()

    out = func(img, 1.2)

    np.testing.assert_array_equal(img, before)
    assert not np.shares_memory(out, img)


@pytest.mark.parametrize("func", [gaussian, subtract_gaussian])
def test_zero_sigma_returns_independent_copy(func):
    """Zero strength disables the filter and returns an independent copy."""
    rng = np.random.default_rng(4)
    img = rng.normal(size=(7, 9))

    out = func(img, 0.0)

    np.testing.assert_array_equal(out, img)
    assert out is not img
    assert not np.shares_memory(out, img)


@pytest.mark.parametrize(
    ("method", "func"),
    [("gaussian", gaussian), ("subtract_gaussian", subtract_gaussian)],
)
def test_apply_filter_dispatches_to_named_function(method, func):
    """The dispatcher matches the corresponding direct function."""
    rng = np.random.default_rng(5)
    img = rng.normal(size=(9, 11))

    out = apply_filter(img, method, 1.2)
    expected = func(img, 1.2)

    np.testing.assert_array_equal(out, expected)


def test_apply_filter_rejects_unknown_method():
    """MATLAB-style or unknown method names are rejected."""
    img = np.zeros((3, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="Unknown filter method"):
        apply_filter(img, "Gaussian", 1.0)
    with pytest.raises(ValueError, match="Unknown filter method"):
        apply_filter(img, "not-a-filter", 1.0)


def test_apply_filter_rejects_non_string_method():
    """The method argument must be a string."""
    img = np.zeros((3, 3), dtype=np.float64)

    with pytest.raises(TypeError, match="method must be a string"):
        apply_filter(img, 1, 1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("sigma", [-1.0, np.nan, np.inf, -np.inf, None])
def test_invalid_sigma_is_rejected(sigma):
    """Negative, non-finite and non-numeric strengths raise ValueError."""
    img = np.zeros((3, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="sigma"):
        gaussian(img, sigma)
    with pytest.raises(ValueError, match="sigma"):
        subtract_gaussian(img, sigma)


@pytest.mark.parametrize("shape", [(5,), (2, 3, 4, 5)])
def test_invalid_ndim_is_rejected(shape):
    """Only 2D images and frame-first 3D stacks are accepted."""
    img = np.zeros(shape, dtype=np.float64)

    with pytest.raises(ValueError, match="2D image or a frame-first 3D stack"):
        gaussian(img, 1.0)


def test_subtract_gaussian_equals_input_minus_gaussian():
    """For positive sigma, -Gaussian is exactly input minus Gaussian."""
    rng = np.random.default_rng(6)
    img = rng.normal(size=(9, 11))

    out = subtract_gaussian(img, 1.2)
    expected = img - gaussian(img, 1.2)

    np.testing.assert_array_equal(out, expected)


def test_nan_propagates_only_within_kernel_support():
    """NaN values propagate locally and do not silently disappear."""
    img = np.zeros((11, 11), dtype=np.float64)
    img[5, 5] = np.nan

    out = gaussian(img, 1.0)

    assert np.isnan(out[5, 5])
    assert np.isnan(out[5, 6])
    assert np.isfinite(out[5, 8])
    assert np.isfinite(out[0, 0])


def test_gaussian_rejects_sigma_too_large_for_kernel():
    """A sigma whose kernel radius overflows raises a clear error."""
    img = np.zeros((3, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="sigma is too large"):
        gaussian(img, 1e308)


def test_gaussian_tiny_sigma_is_numerically_identity():
    """A subnormal sigma is numerically a delta function."""
    rng = np.random.default_rng(7)
    img = rng.normal(size=(7, 9))
    sigma = np.nextafter(0.0, 1.0)

    out = gaussian(img, float(sigma))

    np.testing.assert_array_equal(out, img)
    assert not np.shares_memory(out, img)
