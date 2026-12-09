"""Tests for :mod:`pnanolocz.align`."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import (
    center_of_mass,
    gaussian_filter,
    rotate,
    shift as scipy_shift,
)

import pnanolocz.align as align_module
from pnanolocz.align import (
    ROTATION_COLUMNS,
    TRANSLATION_COLUMNS,
    Rotation,
    Translation,
    _align_movie,
    _align_rotation,
    _align_translation,
    _as_image,
    _as_stack,
    _corr2,
    _method_key,
    _parabolic_offset,
    _peak_abs,
    _peak_max,
    _rotate_stack,
    _threshold_pair,
    _validate_angle_range,
    _validate_filt_cr,
    _validate_pixel_shift,
    _validate_ref_origin,
    _zoom_peak_offset,
    align_iterate,
    align_movie,
    align_rot,
    align_trans,
    im_to_polar,
)
from pnanolocz.construct_particle_stack import construct_particle_stack

# --- helpers and fixtures ------------------------------------------------


def _blob() -> np.ndarray:
    """Return a smooth Gaussian blob, used as a simple particle image."""
    yy, xx = np.mgrid[:64, :64]
    return np.exp(-((yy - 32) ** 2 + (xx - 32) ** 2) / (2.0 * 1.5**2))


def _shift(img: np.ndarray, dy: float, dx: float) -> np.ndarray:
    """Return ``img`` shifted by ``dy``/``dx`` pixels."""
    return scipy_shift(img, shift=(dy, dx), order=3, mode="constant", cval=0.0)


@pytest.fixture
def blob() -> np.ndarray:
    """Return a smooth Gaussian blob, used as a simple particle image."""
    return _blob()


@pytest.fixture
def asymmetric() -> np.ndarray:
    """Return an asymmetric shape so rotation angles are well defined."""
    img = np.zeros((96, 96), dtype=np.float64)
    img[30:52, 34:41] = 1.0  # vertical stem
    img[46:52, 34:62] = 0.8  # horizontal foot
    img[20:26, 52:58] = 0.6  # marker that breaks symmetry
    return gaussian_filter(img, sigma=1.0)


@pytest.fixture
def shift_blob(blob: np.ndarray) -> Callable[[float, float], np.ndarray]:
    """Return a function that shifts ``blob`` by ``dy``/``dx`` pixels."""

    def _shift_blob(dy: float, dx: float) -> np.ndarray:
        return _shift(blob, dy, dx)

    return _shift_blob


@pytest.fixture
def empty_stack() -> np.ndarray:
    """Return an empty frame-first stack with the default blob shape."""
    return np.zeros((0, 64, 64), dtype=np.float64)


# --- records -------------------------------------------------------------


def test_translation_record_contract() -> None:
    """The translation record exposes its fields and mirrors them as a dict."""
    record = Translation(
        frame=np.array([0, 1], dtype=np.intp),
        dx=np.array([0.5, 1.5]),
        dy=np.array([-0.5, 2.0]),
    )

    assert len(record) == 2
    assert list(record.as_dict()) == ["frame", "dx", "dy"]
    assert record.as_dict()["dx"] is record.dx
    assert not hasattr(record, "__dict__")  # slots=True


def test_translation_record_is_frozen() -> None:
    """Fields cannot be rebound after construction."""
    record = Translation(
        frame=np.array([0], dtype=np.intp),
        dx=np.array([0.0]),
        dy=np.array([0.0]),
    )

    with pytest.raises(FrozenInstanceError):
        record.dx = np.array([1.0])  # type: ignore[misc]


def test_rotation_record_contract() -> None:
    """The rotation record exposes its fields and is frozen."""
    record = Rotation(
        frame=np.array([0, 1], dtype=np.intp),
        angle=np.array([-20.0, 0.0]),
    )

    assert len(record) == 2
    assert list(record.as_dict()) == ["frame", "angle"]

    with pytest.raises(FrozenInstanceError):
        record.angle = np.array([0.0, 0.0])  # type: ignore[misc]


def test_column_constants_match_records() -> None:
    """The exported column tuples follow the frozen record fields."""
    assert TRANSLATION_COLUMNS == ("frame", "dx", "dy")
    assert ROTATION_COLUMNS == ("frame", "angle")


# --- shared helpers ------------------------------------------------------


def test_as_stack_promotes_2d_and_zeroes_nonfinite() -> None:
    """A 2D image becomes a single frame and NaN/Inf values become zero."""
    stack = _as_stack(np.array([[np.nan, 1.0], [np.inf, -np.inf]]))

    assert stack.shape == (1, 2, 2)
    assert stack.dtype == np.float64
    assert np.isfinite(stack).all()
    assert stack[0, 0, 0] == 0.0
    assert stack[0, 1, 0] == 0.0
    assert stack[0, 1, 1] == 0.0


def test_as_stack_rejects_wrong_rank() -> None:
    """Only 2D and 3D input is accepted."""
    with pytest.raises(ValueError, match="must be 2D or 3D"):
        _as_stack(np.zeros((2, 2, 2, 2)))


def test_as_image_requires_2d() -> None:
    """The reference must be a single 2D image."""
    with pytest.raises(ValueError, match="ref must be 2D"):
        _as_image(np.zeros((2, 64, 64)))


def test_parabolic_offset_handles_border_peak_and_asymmetry() -> None:
    """Border peaks are not refined; asymmetric peaks get a signed offset."""
    corr = np.zeros((8, 8), dtype=np.float64)
    corr[0, 0] = 1.0
    xo, yo = _parabolic_offset(corr, 0, 0)
    assert xo == pytest.approx(0.0, abs=0.02)
    assert yo == pytest.approx(0.0, abs=0.02)

    corr = np.zeros((8, 8), dtype=np.float64)
    corr[4, 4] = 1.0
    xo, yo = _parabolic_offset(corr, 4, 4)
    assert xo == pytest.approx(0.0, abs=0.02)
    assert yo == pytest.approx(0.0, abs=0.02)

    corr = np.zeros((8, 8), dtype=np.float64)
    corr[4, 4] = 1.0
    corr[4, 5] = 0.8
    corr[4, 3] = 0.2
    xo, _ = _parabolic_offset(corr, 4, 4)
    assert xo > 0.0


def test_peak_max_uses_signed_correlation() -> None:
    """Polar peak selection prefers the signed maximum, not the largest magnitude."""
    corr = np.array([[-0.9, 0.6], [0.1, 0.2]])

    assert _peak_abs(corr) == (0, 0)
    assert _peak_max(corr) == (0, 1)


def test_zoom_peak_offset_skips_too_small_window() -> None:
    """A window smaller than 3x3 cannot be refined."""
    assert _zoom_peak_offset(np.ones((2, 2)), 0, 0) == (0.0, 0.0)


def test_corr2_constant_images_returns_zero() -> None:
    """Constant images have no correlation direction."""
    assert _corr2(np.ones((4, 4)), np.ones((4, 4))) == 0.0


def test_validate_pixel_shift_rejects_negative_and_nonfinite() -> None:
    """The local-search limit must be finite and non-negative."""
    for value in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="pixel_shift"):
            _validate_pixel_shift(value)


def test_validate_filt_cr_rejects_negative_and_nonfinite() -> None:
    """The correlation filter sigma must be finite and non-negative."""
    assert _validate_filt_cr(0) == 0.0
    for value in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="filt_cr"):
            _validate_filt_cr(value)


def test_validate_angle_range_rejects_bad_ranges() -> None:
    """The angle range needs two finite values with min < max."""
    with pytest.raises(ValueError, match="two values"):
        _validate_angle_range((1.0,))

    with pytest.raises(ValueError, match="must be finite"):
        _validate_angle_range((0.0, np.inf))

    with pytest.raises(ValueError, match="min < max"):
        _validate_angle_range((1.0, 1.0))


def test_validate_ref_origin_defaults_and_checks_values() -> None:
    """The reference origin defaults to the top-left corner and is validated."""
    assert _validate_ref_origin(None) == (0.0, 0.0)
    assert _validate_ref_origin((0, 1)) == (0.0, 1.0)

    with pytest.raises(ValueError, match="two values"):
        _validate_ref_origin((0.0,))

    with pytest.raises(ValueError, match="must be finite"):
        _validate_ref_origin((0.0, np.nan))


def test_method_key_is_case_insensitive() -> None:
    """Method names are stripped, lower-cased and checked against the options."""
    assert _method_key(" NCC ", {"ncc", "fft"}) == "ncc"

    with pytest.raises(ValueError, match="method must be"):
        _method_key("cross corr", {"ncc", "fft"})


# --- translation ---------------------------------------------------------


def test_align_trans_schema_and_identity(blob: np.ndarray) -> None:
    """A reference correlated with itself gives zero shifts and the right columns."""
    res = align_trans(np.stack([blob, blob]), blob)

    assert list(res.columns) == ["frame", "dx", "dy"]
    assert len(res) == 2
    assert res["frame"].tolist() == [0, 1]
    assert np.issubdtype(res["frame"].dtype, np.integer)
    assert res["dx"].tolist() == pytest.approx([0.0, 0.0], abs=0.02)
    assert res["dy"].tolist() == pytest.approx([0.0, 0.0], abs=0.02)


@pytest.mark.parametrize("method", ["ncc", "fft"])
@pytest.mark.parametrize("dy, dx", [(2.0, 3.0), (0.5, 1.5), (-1.0, 2.5)])
def test_align_trans_recovers_known_shift(
    blob: np.ndarray,
    shift_blob: Callable[[float, float], np.ndarray],
    method: str,
    dy: float,
    dx: float,
) -> None:
    """Both correlation methods recover integer and sub-pixel shifts."""
    stack = np.stack([blob, shift_blob(dy, dx)])

    result = align_trans(stack, blob, method=method)

    assert result.loc[1, "dx"] == pytest.approx(dx, abs=0.05)
    assert result.loc[1, "dy"] == pytest.approx(dy, abs=0.05)


def test_align_trans_subpix_vs_integer(blob: np.ndarray) -> None:
    """Sub-pixel refinement recovers half pixels; without it the peak is integer."""
    stack = np.stack([blob, _shift(blob, 0.5, 1.5)])

    refined = align_trans(stack, blob, sub_pix=True)
    integer = align_trans(stack, blob, sub_pix=False)

    assert refined.loc[1, "dx"] == pytest.approx(1.5, abs=0.05)
    assert refined.loc[1, "dy"] == pytest.approx(0.5, abs=0.05)
    assert integer.loc[1, "dx"] == pytest.approx(2.0, abs=0.05)
    assert integer.loc[1, "dy"] == pytest.approx(1.0, abs=0.05)


def test_align_trans_tracks_drift_with_pixel_shift(blob: np.ndarray) -> None:
    """The local-search branch follows a per-frame drift of one pixel."""
    stack = np.stack([_shift(blob, float(step), float(step)) for step in range(6)])

    result = align_trans(stack, blob, pixel_shift=3.0)

    assert result["dx"].to_numpy() == pytest.approx(np.arange(6.0), abs=0.1)
    assert result["dy"].to_numpy() == pytest.approx(np.arange(6.0), abs=0.1)


def test_align_trans_global_fallback(blob: np.ndarray) -> None:
    """A window that always leaves the map falls back to a global search."""
    stack = np.stack([_shift(blob, float(step), float(step)) for step in range(4)])

    result = align_trans(stack, blob, pixel_shift=100.0)

    assert result["dx"].to_numpy() == pytest.approx(np.arange(4.0), abs=0.1)
    assert result["dy"].to_numpy() == pytest.approx(np.arange(4.0), abs=0.1)


def test_align_trans_noisy_subpixel() -> None:
    """A noisy image still recovers a half-pixel shift."""
    rng = np.random.default_rng(0)
    base = _blob()
    noisy = base + 0.02 * rng.normal(size=base.shape)
    stack = np.stack([noisy, _shift(noisy, 0.5, 1.5)])

    result = align_trans(stack, noisy)

    assert result.loc[1, "dx"] == pytest.approx(1.5, abs=0.2)
    assert result.loc[1, "dy"] == pytest.approx(0.5, abs=0.2)


def test_align_trans_accepts_2d_image(blob: np.ndarray) -> None:
    """A single 2D image is treated as one frame."""
    res = align_trans(blob, blob)

    assert len(res) == 1
    assert res.loc[0, "frame"] == 0
    assert res.loc[0, "dx"] == pytest.approx(0.0, abs=0.02)
    assert res.loc[0, "dy"] == pytest.approx(0.0, abs=0.02)


def test_align_trans_empty_stack_returns_empty_table(
    blob: np.ndarray,
    empty_stack: np.ndarray,
) -> None:
    """An empty stack keeps the schema instead of raising."""
    table = align_trans(empty_stack, blob)

    assert table.empty
    assert list(table.columns) == ["frame", "dx", "dy"]


def test_align_trans_rejects_mismatched_ref(blob: np.ndarray) -> None:
    """A reference that is not frame-sized is rejected."""
    with pytest.raises(ValueError, match="same shape"):
        align_trans(np.stack([blob, blob]), blob[16:48, 16:48])


def test_align_trans_rejects_bad_pixel_shift(blob: np.ndarray) -> None:
    """Invalid local-search limits are rejected."""
    with pytest.raises(ValueError, match="pixel_shift"):
        align_trans(blob, blob, pixel_shift=-1.0)


def test_align_trans_rejects_bad_method(blob: np.ndarray) -> None:
    """Legacy and unknown method names are rejected."""
    with pytest.raises(ValueError, match="method must be"):
        align_trans(blob, blob, method="Cross corr")


def test_align_trans_exposes_version() -> None:
    """The public entry point carries a version, like the other modules."""
    assert align_trans.__version__ == "0.1.0"


def test_align_trans_table_has_only_computed_columns(blob: np.ndarray) -> None:
    """The table is a plain DataFrame with only the computed columns."""
    res = align_trans(np.stack([blob, blob]), blob)

    assert isinstance(res, pd.DataFrame)
    assert set(res.columns) == {"frame", "dx", "dy"}
    assert "angle" not in res.columns
    assert "id" not in res.columns


def test_align_translation_returns_record(blob: np.ndarray) -> None:
    """The private stage returns the record the public table is built from."""
    record = _align_translation(
        np.stack([blob, blob]),
        blob,
        pixel_shift=0.0,
        sub_pix=True,
        method="ncc",
    )

    assert isinstance(record, Translation)
    assert list(record.as_dict()) == ["frame", "dx", "dy"]
    assert len(record) == 2


# --- rotation ------------------------------------------------------------


def test_align_rot_recovers_known_angle(asymmetric: np.ndarray) -> None:
    """A target rotated by +20 degrees should need about -20 degrees."""
    target = rotate(
        asymmetric,
        angle=20.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(target, asymmetric, angle_range=(-60.0, 60.0))

    assert list(res.columns) == ["frame", "angle"]
    assert len(res) == 1
    assert res.loc[0, "angle"] == pytest.approx(-20.0, abs=0.1)


def test_align_rot_narrow_range_uses_fine_step(asymmetric: np.ndarray) -> None:
    """A range of at most 20 degrees uses the 0.2 degree scan step."""
    target = rotate(
        asymmetric,
        angle=5.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(target, asymmetric, angle_range=(-10.0, 10.0))

    assert res.loc[0, "angle"] == pytest.approx(-5.0, abs=0.6)


def test_align_rot_accepts_stack_and_keeps_ids(asymmetric: np.ndarray) -> None:
    """A 3D target gives one row per frame, with 0-based frame numbers."""
    target = rotate(
        asymmetric,
        angle=15.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(
        np.stack([asymmetric, target]), asymmetric, angle_range=(-45.0, 45.0)
    )

    assert len(res) == 2
    assert res["frame"].tolist() == [0, 1]
    assert res.loc[0, "angle"] == pytest.approx(0.0, abs=0.05)
    assert res.loc[1, "angle"] == pytest.approx(-15.0, abs=0.5)


@pytest.mark.parametrize("angle", [30.0, -30.0, 179.0, -179.0])
def test_align_rot_polar_recovers_angle(asymmetric: np.ndarray, angle: float) -> None:
    """Polar correlation recovers moderate angles and angles near 180 degrees."""
    target = rotate(
        asymmetric,
        angle=angle,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(
        target,
        asymmetric,
        angle_range=(-180.0, 180.0),
        method="polar",
    )

    assert res.loc[0, "angle"] == pytest.approx(-angle, abs=1.0)


def test_align_rot_polar_narrow_range(asymmetric: np.ndarray) -> None:
    """Polar correlation searches a restricted window without zeroing real angles."""
    target = rotate(
        asymmetric,
        angle=10.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(target, asymmetric, angle_range=(-20.0, 20.0), method="polar")

    assert res.loc[0, "angle"] == pytest.approx(-10.0, abs=1.0)


def test_align_rot_polar_local_range_boundary(asymmetric: np.ndarray) -> None:
    """A local search window still uses the true neighbours of the peak."""
    target = rotate(
        asymmetric,
        angle=9.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(target, asymmetric, angle_range=(-10.0, 10.0), method="polar")

    assert res.loc[0, "angle"] == pytest.approx(-9.0, abs=0.8)
    assert -10.0 <= res.loc[0, "angle"] <= 10.0


def test_align_rot_polar_non_integer_range_stays_inside(
    asymmetric: np.ndarray,
) -> None:
    """The refined angle stays inside a non-integer requested range."""
    target = rotate(
        asymmetric,
        angle=9.0,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    res = align_rot(target, asymmetric, angle_range=(-10.5, 9.5), method="polar")

    assert -10.5 <= res.loc[0, "angle"] <= 9.5


def test_align_rot_polar_degenerate_range(asymmetric: np.ndarray) -> None:
    """A range narrower than one degree still returns a value inside it."""
    res = align_rot(asymmetric, asymmetric, angle_range=(0.2, 0.8), method="polar")

    assert 0.2 <= res.loc[0, "angle"] <= 0.8


@pytest.mark.parametrize("angle_range", [(200.0, 300.0), (0.0, 360.0)])
def test_align_rot_polar_rejects_out_of_range(
    asymmetric: np.ndarray,
    angle_range: tuple[float, float],
) -> None:
    """Polar correlation rejects ranges it cannot search."""
    with pytest.raises(ValueError, match="within \\[-180, 180\\]"):
        align_rot(asymmetric, asymmetric, angle_range=angle_range, method="polar")


def test_align_rot_empty_stack_returns_empty_table(
    asymmetric: np.ndarray,
) -> None:
    """An empty target keeps the schema instead of raising."""
    table = align_rot(np.zeros((0, 96, 96)), asymmetric, angle_range=(-10.0, 10.0))

    assert table.empty
    assert list(table.columns) == ["frame", "angle"]


def test_align_rot_rejects_mismatched_ref(asymmetric: np.ndarray) -> None:
    """A reference that is not frame-sized is rejected."""
    with pytest.raises(ValueError, match="same shape"):
        align_rot(asymmetric[8:88, 8:88], asymmetric)


def test_align_rot_rejects_bad_method_and_range(asymmetric: np.ndarray) -> None:
    """Bad method names and reversed angle ranges are rejected."""
    with pytest.raises(ValueError, match="method must be"):
        align_rot(asymmetric, asymmetric, method="Rotation corr")

    with pytest.raises(ValueError, match="min < max"):
        align_rot(asymmetric, asymmetric, angle_range=(10.0, 0.0))


def test_im_to_polar_shape(blob: np.ndarray) -> None:
    """The polar transform returns the requested radial/angular sampling."""
    polar = im_to_polar(blob, 0.0, 1.0, 12, 36)

    assert isinstance(polar, np.ndarray)
    assert polar.shape == (12, 36)
    assert np.isfinite(polar).all()


def test_im_to_polar_rejects_nonfinite_radius(blob: np.ndarray) -> None:
    """The radius range must be finite."""
    with pytest.raises(ValueError, match="r_min and r_max must be finite"):
        im_to_polar(blob, 0.0, np.inf, 12, 36)


def test_im_to_polar_rejects_bad_sampling(blob: np.ndarray) -> None:
    """The sample counts must be positive."""
    with pytest.raises(
        ValueError,
        match="radial_samples and angular_samples must be positive",
    ):
        im_to_polar(blob, 0.0, 1.0, 0, 36)


def test_align_rot_and_polar_expose_versions() -> None:
    """The public entry points carry a version, like the other modules."""
    assert align_rot.__version__ == "0.1.0"
    assert im_to_polar.__version__ == "0.1.0"


def test_align_rotation_returns_record(asymmetric: np.ndarray) -> None:
    """The private stage returns the record the public table is built from."""
    record = _align_rotation(
        np.stack([asymmetric]),
        asymmetric,
        angle_range=(-10.0, 10.0),
        method="rotate",
    )

    assert isinstance(record, Rotation)
    assert list(record.as_dict()) == ["frame", "angle"]
    assert len(record) == 1


# --- movie ---------------------------------------------------------------


@pytest.mark.parametrize("method", ["ncc", "fft"])
def test_align_movie_recovers_drift(
    blob: np.ndarray,
    shift_blob: Callable[[float, float], np.ndarray],
    method: str,
) -> None:
    """Movie drift uses the same displacement convention as align_trans."""
    stack = np.stack([blob, shift_blob(1.0, -2.0)])

    res = align_movie(stack, blob, method=method)

    assert list(res.columns) == ["frame", "dx", "dy"]
    assert len(res) == 2
    assert res.loc[0, "dx"] == pytest.approx(0.0, abs=0.02)
    assert res.loc[0, "dy"] == pytest.approx(0.0, abs=0.02)
    assert res.loc[1, "dx"] == pytest.approx(-2.0, abs=0.05)
    assert res.loc[1, "dy"] == pytest.approx(1.0, abs=0.05)


def test_align_movie_cropped_reference(
    blob: np.ndarray,
    shift_blob: Callable[[float, float], np.ndarray],
) -> None:
    """A cropped reference plus ref_origin recovers full-frame drift."""
    crop = blob[16:48, 16:48]
    stack = np.stack([blob, shift_blob(2.0, 3.0)])

    res = align_movie(stack, crop, ref_origin=(16, 16))

    assert res.loc[1, "dx"] == pytest.approx(3.0, abs=0.05)
    assert res.loc[1, "dy"] == pytest.approx(2.0, abs=0.05)


def test_align_movie_cropped_reference_asymmetric(
    blob: np.ndarray,
    shift_blob: Callable[[float, float], np.ndarray],
) -> None:
    """A non-square, off-centre crop keeps the x/y and row/column order right."""
    crop = blob[30:62, 16:64]
    assert crop.shape == (32, 48)
    stack = np.stack([blob, shift_blob(2.0, 3.0)])

    res = align_movie(stack, crop, ref_origin=(16, 30))

    assert res.loc[1, "dx"] == pytest.approx(3.0, abs=0.05)
    assert res.loc[1, "dy"] == pytest.approx(2.0, abs=0.05)


def test_align_movie_cropped_reference_zero_drift(blob: np.ndarray) -> None:
    """A cropped reference at rest reports zero displacement."""
    crop = blob[16:48, 16:48]
    stack = np.stack([blob, blob])

    res = align_movie(stack, crop, ref_origin=(16, 16))

    assert res.loc[0, "dx"] == pytest.approx(0.0, abs=0.05)
    assert res.loc[0, "dy"] == pytest.approx(0.0, abs=0.05)


def test_align_movie_crop_without_origin_is_offset(blob: np.ndarray) -> None:
    """Omitting ref_origin treats the crop as if it started at (0, 0)."""
    crop = blob[16:48, 16:48]

    res = align_movie(np.stack([blob, blob]), crop)

    assert abs(res.loc[0, "dx"]) > 1.0 or abs(res.loc[0, "dy"]) > 1.0


def test_align_movie_fft_rejects_cropped_reference(
    blob: np.ndarray,
) -> None:
    """FFT requires a frame-sized reference."""
    crop = blob[16:48, 16:48]

    with pytest.raises(ValueError, match="same shape"):
        align_movie(np.stack([blob, blob]), crop, ref_origin=(16, 16), method="fft")


def test_align_movie_rejects_ref_origin_outside_frame(blob: np.ndarray) -> None:
    """The crop must fit inside the frame."""
    crop = blob[16:48, 16:48]

    with pytest.raises(ValueError, match="fit inside"):
        align_movie(np.stack([blob, blob]), crop, ref_origin=(40, 40))


def test_align_movie_tracks_drift_with_pixel_shift(blob: np.ndarray) -> None:
    """The movie tracking window follows a per-frame drift of one pixel."""
    stack = np.stack([_shift(blob, float(step), float(step)) for step in range(6)])

    result = align_movie(stack, blob, pixel_shift=3.0)

    assert result["dx"].to_numpy() == pytest.approx(np.arange(6.0), abs=0.1)
    assert result["dy"].to_numpy() == pytest.approx(np.arange(6.0), abs=0.1)


def test_align_movie_filt_cr(
    blob: np.ndarray,
    shift_blob: Callable[[float, float], np.ndarray],
) -> None:
    """Smoothing the correlation map still recovers the drift."""
    stack = np.stack([blob, shift_blob(2.0, 1.0)])

    res = align_movie(stack, blob, filt_cr=1.0)

    assert res.loc[1, "dx"] == pytest.approx(1.0, abs=0.2)
    assert res.loc[1, "dy"] == pytest.approx(2.0, abs=0.2)


def test_align_movie_empty_stack_returns_empty_table(
    blob: np.ndarray,
    empty_stack: np.ndarray,
) -> None:
    """An empty stack keeps the schema instead of raising."""
    table = align_movie(empty_stack, blob)

    assert table.empty
    assert list(table.columns) == ["frame", "dx", "dy"]


def test_align_movie_requires_reference(blob: np.ndarray) -> None:
    """A reference is always required."""
    with pytest.raises(ValueError, match="ref is required"):
        align_movie(blob, None)  # type: ignore[arg-type]


def test_align_movie_rejects_non_2d_reference(blob: np.ndarray) -> None:
    """The reference must be a 2D image."""
    with pytest.raises(ValueError, match="ref must be 2D"):
        align_movie(blob, np.zeros((2, 64, 64)))


def test_align_movie_rejects_bad_pixel_shift_and_filter(blob: np.ndarray) -> None:
    """Invalid tracking limits and filter sigmas are rejected."""
    with pytest.raises(ValueError, match="pixel_shift"):
        align_movie(blob, blob, pixel_shift=np.nan)

    with pytest.raises(ValueError, match="filt_cr"):
        align_movie(blob, blob, filt_cr=-1.0)


def test_align_movie_exposes_version() -> None:
    """The public entry point carries a version, like the other modules."""
    assert align_movie.__version__ == "0.1.0"


def test_align_movie_returns_translation_record(blob: np.ndarray) -> None:
    """The private stage returns the record the public table is built from."""
    record = _align_movie(
        np.stack([blob, blob]),
        blob,
        pixel_shift=0.0,
        sub_pix=True,
        filt_cr=0.0,
        method="ncc",
        effective_shape=(64.0, 64.0),
    )

    assert isinstance(record, Translation)
    assert list(record.as_dict()) == ["frame", "dx", "dy"]
    assert len(record) == 2


# --- iterative alignment -------------------------------------------------


def _iterate_frame(shape: tuple[int, int] = (64, 64)) -> np.ndarray:
    """Return a full frame with an asymmetric particle at (32, 32)."""
    img = np.zeros(shape, dtype=np.float64)
    img[22:44, 26:33] = 1.0
    img[38:44, 26:54] = 0.8
    img[12:18, 44:50] = 0.6
    return gaussian_filter(img, sigma=1.0)


def _centred_particle() -> np.ndarray:
    """Return the 21x21 crop of the asymmetric particle, centred."""
    frame = _iterate_frame()
    locs = pd.DataFrame({"x": [32.0], "y": [32.0], "frame": [0.0]})
    return construct_particle_stack(frame, np.zeros((1, 21, 21)), locs, xtra=0)[0]


def _frame_and_locs() -> tuple[np.ndarray, pd.DataFrame]:
    """Return a full frame and a one-particle table pointing at it."""
    frame = _iterate_frame()
    locs = pd.DataFrame({"x": [32.0], "y": [32.0], "frame": [0], "angle": [0.0]})
    return frame, locs


def _asymmetric_particle(size: int = 25) -> np.ndarray:
    """Return an asymmetric particle whose centroid is its crop centre."""
    centre = size // 2
    yy, xx = np.mgrid[:size, :size]
    particle = 0.5 * np.exp(-((yy - centre) ** 2 + (xx - centre) ** 2) / (2.0 * 1.2**2))
    for (dy, dx), weight in (
        ((-4, -1), 1.0),
        ((2, -3), 1.0),
        ((2, 4), 1.0),
    ):
        particle += weight * np.exp(
            -((yy - (centre + dy)) ** 2 + (xx - (centre + dx)) ** 2) / (2.0 * 1.0**2)
        )
    return np.asarray(particle, dtype=np.float64)


def _place_particle(
    particle: np.ndarray,
    x: float,
    y: float,
    *,
    angle: float = 0.0,
    shape: tuple[int, int] = (64, 64),
) -> np.ndarray:
    """Place a rotated particle crop at ``(x, y)`` in a blank frame."""
    rotated = rotate(
        particle,
        angle=angle,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )
    centre = particle.shape[0] // 2
    top = int(round(y)) - centre
    left = int(round(x)) - centre
    frame = np.zeros(shape, dtype=np.float64)
    frame[top : top + particle.shape[0], left : left + particle.shape[1]] = rotated
    return frame


def test_align_iterate_zero_iterations_returns_inputs() -> None:
    """No passes returns the particle stack, table and reference unchanged."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    stack, table, ref = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=0,
        rotation_iterations=0,
    )

    assert stack.shape == particles.shape
    assert np.allclose(stack, particles)
    assert np.allclose(ref, reference)
    assert list(table.columns) == ["x", "y", "frame", "angle"]
    assert table.index.tolist() == [0]
    assert table.loc[0, "frame"] == 0
    assert table.loc[0, "x"] == pytest.approx(32.0)
    assert table.loc[0, "y"] == pytest.approx(32.0)


def test_align_iterate_translation_pass_leaves_centred_particle_alone() -> None:
    """A centred, unrotated particle needs no translation."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    stack, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=1,
        rotation_iterations=0,
    )

    assert stack.shape == particles.shape
    assert table.loc[0, "x"] == pytest.approx(32.0, abs=0.5)
    assert table.loc[0, "y"] == pytest.approx(32.0, abs=0.5)


def test_align_iterate_rotation_pass_leaves_aligned_particle_alone() -> None:
    """An already aligned particle needs no rotation."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    stack, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=0,
        rotation_iterations=1,
        max_rotation=20.0,
    )

    assert stack.shape == particles.shape
    assert table.loc[0, "angle"] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize("angle", [0.0, 45.0, 90.0, -90.0])
def test_align_iterate_recovers_known_translation(angle: float) -> None:
    """A known image offset is recovered even when the crop is rotated."""
    yy, xx = np.mgrid[:64, :64]
    frame = np.exp(-((yy - 30.7) ** 2 + (xx - 35.3) ** 2) / (2.0 * 1.5**2))

    cy, cx = np.mgrid[:21, :21]
    reference = np.exp(-((cy - 10.0) ** 2 + (cx - 10.0) ** 2) / (2.0 * 1.5**2))

    locs = pd.DataFrame(
        {
            "x": [32.0],
            "y": [32.0],
            "frame": [0],
            "angle": [angle],
        },
        index=[14],
    )
    particles = construct_particle_stack(frame, reference, locs)

    stack, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=1,
        rotation_iterations=0,
        max_translation=10.0,
        update_reference=False,
    )

    assert table.loc[14, "x"] == pytest.approx(35.3, abs=0.05)
    assert table.loc[14, "y"] == pytest.approx(30.7, abs=0.05)
    assert table.loc[14, "angle"] == angle
    pd.testing.assert_index_equal(table.index, locs.index)

    error_before = np.mean((particles[0] - reference) ** 2)
    error_after = np.mean((stack[0] - reference) ** 2)
    assert error_after < error_before


@pytest.mark.parametrize("true_angle", [20.0, -15.0])
def test_align_iterate_recovers_known_rotation(true_angle: float) -> None:
    """A known particle rotation is recovered and reduces the image error."""
    particle = _asymmetric_particle()
    frame = _place_particle(particle, 32.0, 32.0, angle=true_angle)
    locs = pd.DataFrame(
        {
            "x": [32.0],
            "y": [32.0],
            "frame": [0],
            "angle": [0.0],
        },
        index=[7],
    )
    particles = construct_particle_stack(frame, particle, locs)

    stack, table, _ = align_iterate(
        frame,
        particles,
        particle,
        locs,
        translation_iterations=0,
        rotation_iterations=1,
        max_rotation=45.0,
        update_reference=False,
    )

    assert table.loc[7, "angle"] == pytest.approx(-true_angle, abs=0.1)
    pd.testing.assert_index_equal(table.index, locs.index)

    error_before = np.mean((particles[0] - particle) ** 2)
    error_after = np.mean((stack[0] - particle) ** 2)
    assert error_after < error_before


@pytest.mark.parametrize("true_angle", [15.0, -20.0])
def test_align_iterate_even_crop_rotation(true_angle: float) -> None:
    """An even-sized crop still recovers a known rotation."""
    particle = _asymmetric_particle(20)
    rotated = rotate(
        particle,
        angle=true_angle,
        reshape=False,
        order=3,
        mode="constant",
        cval=0.0,
    )

    centre = particle.shape[0] // 2
    cy, cx = center_of_mass(rotated)
    rotated = scipy_shift(
        rotated,
        shift=(centre - cy, centre - cx),
        order=3,
        mode="constant",
        cval=0.0,
    )

    frame = np.zeros((64, 64), dtype=np.float64)
    frame[
        32 - centre : 32 - centre + particle.shape[0],
        32 - centre : 32 - centre + particle.shape[1],
    ] = rotated

    locs = pd.DataFrame(
        {
            "x": [32.0],
            "y": [32.0],
            "frame": [0],
            "angle": [0.0],
        },
        index=[5],
    )
    particles = construct_particle_stack(frame, particle, locs)

    stack, table, _ = align_iterate(
        frame,
        particles,
        particle,
        locs,
        translation_iterations=0,
        rotation_iterations=1,
        max_rotation=45.0,
        update_reference=False,
    )

    assert table.loc[5, "angle"] == pytest.approx(-true_angle, abs=0.8)
    pd.testing.assert_index_equal(table.index, locs.index)

    error_before = np.mean((particles[0] - particle) ** 2)
    error_after = np.mean((stack[0] - particle) ** 2)
    assert error_after < error_before


@pytest.mark.parametrize("angle", [45.0, 90.0, 180.0])
def test_rotate_stack_even_crop_keeps_centre_and_fallback(angle: float) -> None:
    """A 20x20 crop rotates about construct's integer centre, including fallback."""
    particle = _asymmetric_particle(20)
    rotated = _rotate_stack(particle[np.newaxis, :, :], np.array([angle]))

    cy, cx = center_of_mass(rotated[0])
    assert cy == pytest.approx(10.0, abs=0.01)
    assert cx == pytest.approx(10.0, abs=0.01)

    frame = np.zeros((64, 64), dtype=np.float64)
    locs = pd.DataFrame(
        {
            "x": [-10.0],
            "y": [32.0],
            "frame": [0],
            "angle": [angle],
        },
        index=[5],
    )
    with pytest.warns(RuntimeWarning, match=r"ids: \[5\]"):
        fallback = construct_particle_stack(frame, rotated, locs)

    cy, cx = center_of_mass(fallback[0])
    assert cy == pytest.approx(10.0, abs=0.01)
    assert cx == pytest.approx(10.0, abs=0.01)


def test_align_iterate_joint_convergence() -> None:
    """A shifted and rotated particle converges in x, y, angle and image error."""
    true_angle = 15.0
    particle = _asymmetric_particle()
    frame = _place_particle(particle, 34.0, 31.0, angle=true_angle)

    locs = pd.DataFrame(
        {
            "x": [32.4],
            "y": [31.7],
            "frame": [0],
            "angle": [0.0],
        },
        index=[21],
    )
    particles = construct_particle_stack(frame, particle, locs)

    stack, table, _ = align_iterate(
        frame,
        particles,
        particle,
        locs,
        translation_iterations=2,
        rotation_iterations=2,
        max_translation=10.0,
        max_rotation=45.0,
        update_reference=False,
    )

    assert table.loc[21, "x"] == pytest.approx(34.0, abs=0.05)
    assert table.loc[21, "y"] == pytest.approx(31.0, abs=0.05)
    assert table.loc[21, "angle"] == pytest.approx(-true_angle, abs=0.05)
    pd.testing.assert_index_equal(table.index, locs.index)

    error_before = np.mean((particles[0] - particle) ** 2)
    error_after = np.mean((stack[0] - particle) ** 2)
    assert error_after < error_before
    assert error_after < 1e-4


def test_align_iterate_table_uses_particle_index() -> None:
    """The table index is the particle id and columns are named."""
    frame = _iterate_frame()
    locs = pd.DataFrame(
        {
            "x": [32.0, 32.0],
            "y": [32.0, 32.0],
            "frame": [0, 0],
            "angle": [0.0, 0.0],
        }
    )
    particles = np.stack([_centred_particle(), _centred_particle()])
    reference = _centred_particle()

    _, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=0,
        rotation_iterations=0,
    )

    assert table.index.tolist() == [0, 1]
    assert list(table.columns) == ["x", "y", "frame", "angle"]
    assert table["frame"].tolist() == [0, 0]


def test_align_iterate_missing_angle_defaults_to_zero() -> None:
    """An absent angle column is treated as zero rotation."""
    frame, locs = _frame_and_locs()
    locs = locs.drop(columns=["angle"])
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    _, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=0,
        rotation_iterations=0,
    )

    assert table.loc[0, "angle"] == 0.0


def test_align_iterate_empty_particles() -> None:
    """No particles returns an empty stack and table."""
    frame, _ = _frame_and_locs()
    locs = pd.DataFrame({"x": [], "y": [], "frame": [], "angle": []})
    particles = np.zeros((0, 21, 21))
    reference = _centred_particle()

    stack, table, ref = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=1,
        rotation_iterations=1,
    )

    assert stack.shape == (0, 21, 21)
    assert table.empty
    assert list(table.columns) == ["x", "y", "frame", "angle"]
    assert table["frame"].dtype == np.dtype(np.intp)
    assert table["x"].dtype == np.dtype(np.float64)
    assert table["angle"].dtype == np.dtype(np.float64)
    assert len(table.index) == 0
    assert np.allclose(ref, reference)


def test_align_iterate_rejects_non_dataframe() -> None:
    """The localisation table must be a DataFrame."""
    frame, _ = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(TypeError, match="pandas DataFrame"):
        align_iterate(frame, particles, reference, np.zeros((1, 8)))


def test_align_iterate_rejects_missing_columns() -> None:
    """Required columns are validated."""
    frame, _ = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()
    locs = pd.DataFrame({"x": [32.0], "frame": [0]})

    with pytest.raises(ValueError, match="missing required columns"):
        align_iterate(frame, particles, reference, locs)


def test_align_iterate_rejects_bad_iterations() -> None:
    """Iteration counts must be non-negative integers."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="must be an integer"):
        align_iterate(
            frame,
            particles,
            reference,
            locs,
            translation_iterations=1.5,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="must be non-negative"):
        align_iterate(
            frame,
            particles,
            reference,
            locs,
            rotation_iterations=-1,
        )


def test_align_iterate_rejects_mismatched_reference() -> None:
    """The reference must match the particle crop shape."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = np.zeros((20, 20))

    with pytest.raises(ValueError, match="same shape"):
        align_iterate(frame, particles, reference, locs)


def test_align_iterate_rejects_locs_length_mismatch() -> None:
    """The number of rows must match the particle images."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle(), _centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="rows must match"):
        align_iterate(frame, particles, reference, locs)


def test_align_iterate_rejects_wide_polar_range() -> None:
    """Polar rotation is limited to 180 degrees."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="up to 180"):
        align_iterate(
            frame,
            particles,
            reference,
            locs,
            translation_iterations=0,
            rotation_iterations=1,
            rotation_method="polar",
            max_rotation=200.0,
        )


def test_align_iterate_threshold_only_masks_estimation_copies() -> None:
    """A positive threshold masks the estimation copies, not the result."""
    frame, locs = _frame_and_locs()
    locs_before = locs.copy(deep=True)
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()
    particles_before = particles.copy()
    reference_before = reference.copy()

    stack, _, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=1,
        rotation_iterations=0,
        threshold=0.5,
    )

    # The caller's inputs are never modified in place.
    pd.testing.assert_frame_equal(locs, locs_before)
    np.testing.assert_array_equal(particles, particles_before)
    np.testing.assert_array_equal(reference, reference_before)
    # The final stack is rebuilt from the unthresholded full image, so nonzero
    # values at or below the threshold survive instead of being clipped away.
    assert np.any((stack > 0.0) & (stack <= 0.5))
    assert stack.max() > 0.5


def test_align_iterate_estimates_on_thresholded_arrays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The transform stage receives the thresholded copies, not the inputs."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()
    expected_stack, expected_ref = _threshold_pair(particles, reference, 0.5)
    captured: dict[str, np.ndarray] = {}

    real = align_module._align_translation

    def spy(stack: np.ndarray, ref: np.ndarray, **kwargs: object) -> Translation:
        captured["stack"] = np.array(stack, copy=True)
        captured["ref"] = np.array(ref, copy=True)
        return real(stack, ref, **kwargs)

    monkeypatch.setattr(align_module, "_align_translation", spy)
    align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=1,
        rotation_iterations=0,
        threshold=0.5,
    )

    np.testing.assert_array_equal(captured["stack"], expected_stack)
    np.testing.assert_array_equal(captured["ref"], expected_ref)
    # If the thresholding call were dropped, the spy would see the raw stack.
    assert not np.array_equal(captured["stack"], particles)


def test_align_iterate_preserves_detector_index() -> None:
    """The alignment table keeps the detector's stable particle ids."""
    frame, _ = _frame_and_locs()
    locs = pd.DataFrame(
        {
            "x": [32.0, 32.0, 32.0],
            "y": [32.0, 32.0, 32.0],
            "frame": [0, 0, 0],
            "angle": [0.0, 0.0, 0.0],
        },
        index=[3, 7, 12],
    )
    particles = np.stack([_centred_particle()] * len(locs))
    reference = _centred_particle()

    _, table, _ = align_iterate(
        frame,
        particles,
        reference,
        locs,
        translation_iterations=0,
        rotation_iterations=0,
    )

    pd.testing.assert_index_equal(table.index, locs.index)
    assert list(table.columns) == ["x", "y", "frame", "angle"]
    assert table["frame"].dtype == np.dtype(np.intp)
    assert table["x"].dtype == np.dtype(np.float64)
    assert table["angle"].dtype == np.dtype(np.float64)


def test_align_iterate_fallback_warning_reports_detector_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A particle pushed outside the image warns with its detector id, not a row."""
    frame = _iterate_frame()
    locs = pd.DataFrame(
        {
            "x": [32.0],
            "y": [32.0],
            "frame": [0],
            "angle": [0.0],
        },
        index=[14],
    )
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    # Force a deterministic out-of-bounds update instead of relying on a
    # fragile correlation estimate at the image edge.
    def push_out(stack: np.ndarray, ref: np.ndarray, **kwargs: object) -> Translation:
        return Translation(
            frame=np.array([0], dtype=np.intp),
            dx=np.array([-40.0]),
            dy=np.array([0.0]),
        )

    monkeypatch.setattr(align_module, "_align_translation", push_out)

    with pytest.warns(RuntimeWarning, match=r"ids: \[14\]"):
        align_iterate(
            frame,
            particles,
            reference,
            locs,
            translation_iterations=1,
            rotation_iterations=0,
        )


@pytest.mark.parametrize("threshold", [0.0, -1.0])
def test_threshold_pair_nonpositive_threshold_returns_inputs(
    threshold: float,
) -> None:
    """A non-positive threshold disables masking and returns the inputs."""
    stack = np.array([[[-1.0, 0.0, 1.0]]], dtype=np.float64)
    ref = np.array([[0.5, 2.0]], dtype=np.float64)

    masked_stack, masked_ref = _threshold_pair(stack, ref, threshold)

    assert masked_stack is stack
    assert masked_ref is ref


def test_threshold_pair_masks_values_at_or_below_threshold() -> None:
    """Values at or below the threshold are zeroed; larger ones are kept."""
    stack = np.array([[[0.0, 0.5, 1.0], [2.0, -1.0, 0.25]]], dtype=np.float64)
    ref = np.array([[0.0, 1.0], [0.5, 2.0]], dtype=np.float64)
    stack_before = stack.copy()
    ref_before = ref.copy()

    masked_stack, masked_ref = _threshold_pair(stack, ref, 0.5)

    np.testing.assert_array_equal(
        masked_stack,
        np.array([[[0.0, 0.0, 1.0], [2.0, 0.0, 0.0]]]),
    )
    np.testing.assert_array_equal(masked_ref, np.array([[0.0, 1.0], [0.0, 2.0]]))
    np.testing.assert_array_equal(stack, stack_before)
    np.testing.assert_array_equal(ref, ref_before)


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_align_iterate_rejects_bad_max_translation(value: float) -> None:
    """``max_translation`` must be finite and non-negative."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(
        ValueError, match="max_translation must be finite and non-negative"
    ):
        align_iterate(frame, particles, reference, locs, max_translation=value)


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, np.inf, -np.inf])
def test_align_iterate_rejects_bad_max_rotation(value: float) -> None:
    """``max_rotation`` must be finite and positive when rotation runs."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="max_rotation must be finite and positive"):
        align_iterate(
            frame,
            particles,
            reference,
            locs,
            rotation_iterations=1,
            max_rotation=value,
        )


@pytest.mark.parametrize("value", [-1.0, np.nan, np.inf, -np.inf])
def test_align_iterate_rejects_bad_threshold(value: float) -> None:
    """``threshold`` must be finite and non-negative."""
    frame, locs = _frame_and_locs()
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="threshold must be finite and non-negative"):
        align_iterate(frame, particles, reference, locs, threshold=value)


@pytest.mark.parametrize("column", ["x", "y"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_align_iterate_rejects_nonfinite_locs_coordinates(
    column: str, value: float
) -> None:
    """``locs`` x and y coordinates must be finite."""
    frame, locs = _frame_and_locs()
    locs.loc[0, column] = value
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="locs x and y must be finite"):
        align_iterate(frame, particles, reference, locs)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_align_iterate_rejects_nonfinite_frame(value: float) -> None:
    """``locs`` frame indices must be finite."""
    frame, locs = _frame_and_locs()
    locs["frame"] = locs["frame"].astype(np.float64)
    locs.loc[0, "frame"] = value
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="locs frame index must be finite"):
        align_iterate(frame, particles, reference, locs)


@pytest.mark.parametrize("value", [0.5, 1.25])
def test_align_iterate_rejects_fractional_frame(value: float) -> None:
    """``locs`` frame indices must be whole numbers."""
    frame, locs = _frame_and_locs()
    locs["frame"] = locs["frame"].astype(np.float64)
    locs.loc[0, "frame"] = value
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="locs frame index must be an integer"):
        align_iterate(frame, particles, reference, locs)


@pytest.mark.parametrize("value", [-1.0, -2.0])
def test_align_iterate_rejects_negative_frame(value: float) -> None:
    """``locs`` frame indices must be non-negative."""
    frame, locs = _frame_and_locs()
    locs["frame"] = locs["frame"].astype(np.float64)
    locs.loc[0, "frame"] = value
    particles = np.stack([_centred_particle()])
    reference = _centred_particle()

    with pytest.raises(ValueError, match="locs frame index must be non-negative"):
        align_iterate(frame, particles, reference, locs)


def test_align_iterate_exposes_version() -> None:
    """The public entry point carries a version."""
    assert align_iterate.__version__ == "0.1.0"
