"""Numerical regression tests for pnanolocz.construct_particle_stack."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from pnanolocz.construct_particle_stack import construct_particle_stack


def _locs(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a detector-style localisation table (x, y, frame, angle)."""
    return pd.DataFrame(rows, columns=["x", "y", "frame", "angle"])


def _impulse_frame(
    shape: tuple[int, int] = (64, 64),
    center: tuple[int, int] = (40, 30),
) -> np.ndarray:
    """Return a frame with a bright pixel at (row, col)."""
    frame = np.zeros(shape, dtype=np.float64)
    frame[center] = 1.0
    return frame


def _gaussian_frame(
    shape: tuple[int, int] = (64, 64),
    center: tuple[float, float] = (40.3, 30.6),
) -> np.ndarray:
    """Return a Gaussian with a known sub-pixel centre."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((yy - center[0]) ** 2 + (xx - center[1]) ** 2) / (2 * 1.5**2))


def _centre_of_mass(image: np.ndarray) -> tuple[float, float]:
    """Return the intensity-weighted (row, col) centre of a test particle."""
    yy, xx = np.indices(image.shape, dtype=np.float64)
    total = float(image.sum())
    assert np.isfinite(image).all()
    assert total > 0
    return float((yy * image).sum() / total), float((xx * image).sum() / total)


@pytest.mark.parametrize("shape", [(21, 21), (20, 20), (20, 21), (21, 20)])
@pytest.mark.parametrize("xtra", [0, 20])
def test_centres_zero_based(shape: tuple[int, int], xtra: int) -> None:
    """At zero rotation the particle lands at the integer crop centre."""
    frame = _impulse_frame()
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    result = construct_particle_stack(frame, np.zeros(shape), locs, xtra=xtra)

    expected = _impulse_frame(shape, (shape[0] // 2, shape[1] // 2))
    assert result.shape == (1, *shape)
    np.testing.assert_allclose(result[0], expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("center", [(40.3, 30.6), (39.6, 30.2), (40.5, 30.5)])
def test_subpixel_centres(quick: bool, center: tuple[float, float]) -> None:
    """At zero angle both branches correct fractional x and y positions."""
    y, x = center
    frame = _gaussian_frame(center=center)
    locs = _locs([(x, y, 0.0, 0.0)])

    crop = construct_particle_stack(frame, np.zeros((21, 21)), locs, quick=quick)[0]

    np.testing.assert_allclose(_centre_of_mass(crop), (10.0, 10.0), atol=0.01, rtol=0)


def test_quick_branch_uses_linear_subpixel_shift() -> None:
    """A fractional shift distributes an impulse over four known pixels."""
    frame = _impulse_frame()
    locs = _locs([(30.25, 40.4, 0.0, 0.0)])

    crop = construct_particle_stack(frame, np.zeros((21, 21)), locs, quick=True)[0]

    expected = np.zeros((21, 21))
    expected[9, 9] = 0.10
    expected[9, 10] = 0.30
    expected[10, 9] = 0.15
    expected[10, 10] = 0.45
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


def test_uses_named_dataframe_columns() -> None:
    """Column order and unused columns do not affect position or angle."""
    frame = _impulse_frame(center=(32, 38))
    locs = pd.DataFrame(
        {"frame": [0], "angle": [90.0], "y": [32.0], "x": [32.0], "extra": [17]}
    )

    crop = construct_particle_stack(frame, np.zeros((21, 21)), locs)[0]

    expected = _impulse_frame((21, 21), (4, 10))
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("column", ["x", "y", "frame"])
def test_missing_columns_raise(column: str) -> None:
    """Every required column is validated."""
    locs = _locs([(30.0, 40.0, 0.0, 0.0)]).drop(columns=column)

    with pytest.raises(ValueError, match="missing required columns"):
        construct_particle_stack(_impulse_frame(), np.zeros((21, 21)), locs)


def test_rejects_non_dataframe() -> None:
    """The localisation table must be a DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros((1, 21, 21)),
            np.zeros((1, 8)),  # type: ignore[arg-type]
        )


def test_locs_length_mismatch_raises() -> None:
    """A 3D particle stack must contain one image per row."""
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="rows must match"):
        construct_particle_stack(_impulse_frame(), np.zeros((2, 21, 21)), locs)


@pytest.mark.parametrize(
    ("frame_value", "message"),
    [
        (np.nan, "must be finite"),
        (np.inf, "must be finite"),
        (1.5, "must be an integer"),
        (-1.0, "must be non-negative"),
    ],
)
def test_rejects_bad_frame(frame_value: float, message: str) -> None:
    """Frame indices must be finite, integer and non-negative."""
    locs = _locs([(30.0, 40.0, frame_value, 0.0)])

    with pytest.raises(ValueError, match=message):
        construct_particle_stack(_impulse_frame(), np.zeros((21, 21)), locs)


@pytest.mark.parametrize("template_shape", [(21, 21), (0, 21, 21)])
def test_empty_locs_returns_empty_stack(template_shape: tuple[int, ...]) -> None:
    """Both input forms preserve the crop dimensions for zero detections."""
    result = construct_particle_stack(
        _impulse_frame(), np.zeros(template_shape), _locs([])
    )

    assert result.shape == (0, 21, 21)
    assert result.dtype == np.float64


@pytest.mark.parametrize("quick", [False, True])
def test_2d_template_builds_crop_for_every_detection(quick: bool) -> None:
    """A shared template extracts distinct particles from the same frame."""
    frame = _impulse_frame(center=(40, 30))
    frame[20, 10] = 2.0
    frame[55, 50] = 3.0
    locs = _locs(
        [
            (30.0, 40.0, 0.0, 0.0),
            (10.0, 20.0, 0.0, 0.0),
            (50.0, 55.0, 0.0, 0.0),
        ]
    )

    result = construct_particle_stack(frame, np.zeros((21, 21)), locs, quick=quick)

    expected = np.zeros((3, 21, 21))
    expected[:, 10, 10] = [1.0, 2.0, 3.0]
    assert result.shape == expected.shape
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("xtra", [0, 20])
def test_2d_template_is_reused_when_frame_is_out_of_range(xtra: int) -> None:
    """At zero transform the same nonuniform template is used for both rows."""
    template = np.arange(21 * 21, dtype=np.float64).reshape(21, 21)
    locs = _locs([(32.0, 32.0, 5.0, 0.0), (32.0, 32.0, 6.0, 0.0)])

    with pytest.warns(RuntimeWarning, match="could not be cropped"):
        result = construct_particle_stack(_impulse_frame(), template, locs, xtra=xtra)

    assert result.shape == (2, 21, 21)
    np.testing.assert_allclose(
        result, np.stack([template, template]), atol=1e-9, rtol=0
    )


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("xtra", [0, 20])
@pytest.mark.parametrize(
    ("angle", "expected_peak"),
    [
        (0.0, (10, 16)),
        (90.0, (4, 10)),
        (-90.0, (16, 10)),
        (180.0, (10, 4)),
    ],
)
def test_rotates_by_stored_angle(
    quick: bool, xtra: int, angle: float, expected_peak: tuple[int, int]
) -> None:
    """Positive angles rotate anticlockwise, regardless of branch or border."""
    yy, xx = np.mgrid[:64, :64]
    frame = np.exp(-((yy - 32) ** 2 + (xx - 38) ** 2) / 2.0)
    locs = _locs([(32.0, 32.0, 0.0, angle)])

    crop = construct_particle_stack(
        frame, np.zeros((21, 21)), locs, quick=quick, xtra=xtra
    )[0]

    assert np.unravel_index(int(np.argmax(crop)), crop.shape) == expected_peak
    assert crop[expected_peak] == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("quick", [False, True])
def test_rotates_asymmetric_particle(quick: bool) -> None:
    """All landmarks in an asymmetric particle rotate in the correct direction."""
    frame = np.zeros((64, 64))
    frame[32, 32] = 2.0
    frame[32, 38] = 1.0
    frame[28, 30] = 0.5
    locs = _locs([(32.0, 32.0, 0.0, 90.0)])

    crop = construct_particle_stack(frame, np.zeros((21, 21)), locs, quick=quick)[0]

    expected = np.zeros((21, 21))
    expected[10, 10] = 2.0
    expected[4, 10] = 1.0
    expected[12, 6] = 0.5
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


def test_out_of_range_frame_falls_back() -> None:
    """Each invalid frame uses its own nonuniform particle image."""
    particles = np.zeros((2, 21, 21), dtype=np.float64)
    particles[0, 10, 16] = 1.0
    particles[1, 5, 8] = 0.5
    locs = _locs([(30.0, 40.0, 5.0, 0.0), (30.0, 40.0, 6.0, 0.0)])
    locs.index = [7, 3]

    with pytest.warns(RuntimeWarning, match=r"ids: \[7, 3\]"):
        result = construct_particle_stack(_impulse_frame(), particles, locs)

    assert result.shape == particles.shape
    np.testing.assert_allclose(result, particles, atol=1e-10, rtol=0)


@pytest.mark.parametrize(
    ("x", "y"),
    [(-60.0, 50.0), (500.0, 50.0), (50.0, -500.0), (50.0, 500.0)],
)
@pytest.mark.parametrize("xtra", [0, 20])
def test_position_outside_image_falls_back_to_particle_image(
    x: float, y: float, xtra: int
) -> None:
    """Positions too far outside the padded image use the fallback."""
    template = np.zeros((21, 21))
    template[10, 10] = 2.0
    template[5, 16] = 0.5
    locs = _locs([(x, y, 0.0, 0.0)])

    with pytest.warns(RuntimeWarning, match="could not be cropped"):
        result = construct_particle_stack(_impulse_frame(), template, locs, xtra=xtra)

    assert result.shape == (1, 21, 21)
    np.testing.assert_allclose(result[0], template, atol=1e-10, rtol=0)


@pytest.mark.parametrize("xtra", [0, 20])
def test_crop_at_image_edge_is_zero_padded(xtra: int) -> None:
    """A valid edge particle uses image data and zero padding, not fallback."""
    frame = np.arange(1, 65, dtype=np.float64).reshape(8, 8)
    locs = _locs([(0.0, 0.0, 0.0, 0.0)])
    template = np.full((5, 5), -100.0)

    crop = construct_particle_stack(frame, template, locs, xtra=xtra)[0]

    expected = np.zeros((5, 5))
    expected[2:, 2:] = frame[:3, :3]
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("quick", [False, True])
def test_extra_border_preserves_rotated_corner_data(quick: bool) -> None:
    """An extra border supplies source pixels to rotated crop corners."""
    frame = np.ones((64, 64))
    locs = _locs([(32.0, 32.0, 0.0, 45.0)])
    template = np.zeros((21, 21))

    no_border = construct_particle_stack(frame, template, locs, quick=quick, xtra=0)[0]
    with_border = construct_particle_stack(frame, template, locs, quick=quick, xtra=20)[
        0
    ]

    assert no_border[0, 0] == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(with_border, 1.0, atol=1e-6, rtol=0)


def test_rejects_bad_img_rank() -> None:
    """The movie must be a 2D image or a frame-first stack."""
    with pytest.raises(ValueError, match="img must be 2D or 3D"):
        construct_particle_stack(
            np.zeros((2, 2, 2, 2)),
            np.zeros((21, 21)),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
        )


def test_rejects_bad_particle_images_rank() -> None:
    """Particle images must be a 2D template or 3D stack."""
    with pytest.raises(ValueError, match="particle_images must be 2D or 3D"):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros((1, 1, 21, 21)),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
        )


def test_rejects_negative_xtra() -> None:
    """The rotation border must be non-negative."""
    with pytest.raises(ValueError, match="xtra must be non-negative"):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros((21, 21)),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
            xtra=-1,
        )


@pytest.mark.parametrize(
    ("x", "y"),
    [(np.nan, 40.0), (30.0, np.nan), (np.inf, 40.0), (30.0, -np.inf)],
)
def test_rejects_nonfinite_coordinates(x: float, y: float) -> None:
    """Detector coordinates must be finite."""
    with pytest.raises(ValueError, match="locs x and y must be finite"):
        construct_particle_stack(
            _impulse_frame(), np.zeros((21, 21)), _locs([(x, y, 0.0, 0.0)])
        )


@pytest.mark.parametrize("angle", [None, np.nan])
def test_missing_angle_defaults_to_zero(angle: float | None) -> None:
    """An absent angle column or a NaN angle is equivalent to zero."""
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])
    if angle is None:
        locs = locs.drop(columns="angle")
    else:
        locs["angle"] = angle

    result = construct_particle_stack(_impulse_frame(), np.zeros((21, 21)), locs)

    expected = _impulse_frame((21, 21), (10, 10))
    np.testing.assert_allclose(result[0], expected, atol=1e-10, rtol=0)


def test_frame_first_movie_uses_requested_frame() -> None:
    """The frame column selects the actual movie frame, not just its shape."""
    stack = np.zeros((2, 64, 64), dtype=np.float64)
    stack[0, 20, 20] = 1.0
    stack[1, 20, 20] = 2.0
    locs = _locs([(20.0, 20.0, 1.0, 0.0), (20.0, 20.0, 0.0, 0.0)])

    result = construct_particle_stack(stack, np.zeros((21, 21)), locs)

    expected = np.zeros((2, 21, 21))
    expected[:, 10, 10] = [2.0, 1.0]
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)


def test_nonfinite_particle_pixels_are_zeroed() -> None:
    """Non-finite fallback pixels are zeroed without changing finite pixels."""
    template = np.full((21, 21), np.nan)
    template[10, 10] = 1.0
    template[0, 0] = np.inf
    template[0, 1] = -np.inf
    locs = _locs([(32.0, 32.0, 5.0, 0.0)])

    with pytest.warns(RuntimeWarning, match="could not be cropped"):
        crop = construct_particle_stack(_impulse_frame(), template, locs)[0]

    assert np.isfinite(crop).all()
    expected = _impulse_frame((21, 21), (10, 10))
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


def test_nonfinite_image_pixels_are_zeroed() -> None:
    """Non-finite movie pixels are zeroed without changing finite pixels."""
    frame = np.full((64, 64), np.nan)
    frame[40, 30] = 1.0
    frame[41, 31] = np.inf
    frame[39, 29] = -np.inf
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    crop = construct_particle_stack(frame, np.zeros((21, 21)), locs)[0]

    assert np.isfinite(crop).all()
    expected = _impulse_frame((21, 21), (10, 10))
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


def test_crops_follow_locs_row_order() -> None:
    """Curated detection IDs are labels, not indices into the crop stack."""
    movie = np.zeros((3, 64, 64))
    movie[0, 32, 32] = 1.0
    movie[1, 32, 32] = 2.0
    movie[2, 32, 32] = 3.0
    locs = _locs(
        [(32.0, 32.0, 2.0, 0.0), (32.0, 32.0, 0.0, 0.0), (32.0, 32.0, 1.0, 0.0)]
    )
    locs.index = [5, 0, 2]
    original_locs = locs.copy(deep=True)

    result = construct_particle_stack(movie, np.zeros((21, 21)), locs)

    expected = np.zeros((3, 21, 21))
    expected[:, 10, 10] = [3.0, 1.0, 2.0]
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)
    pd.testing.assert_frame_equal(locs, original_locs)


def test_does_not_modify_inputs() -> None:
    """Building a stack must not modify the movie, templates or table."""
    movie = _gaussian_frame()
    movie[40, 30] = np.nan
    template = np.zeros((21, 21))
    template[0, 0] = np.inf
    locs = _locs([(30.6, 40.3, 0.0, 15.0), (30.0, 40.0, 5.0, 0.0)])
    movie_before = movie.copy()
    template_before = template.copy()
    locs_before = locs.copy(deep=True)

    with pytest.warns(RuntimeWarning, match="could not be cropped"):
        construct_particle_stack(movie, template, locs)

    np.testing.assert_array_equal(movie, movie_before)
    np.testing.assert_array_equal(template, template_before)
    pd.testing.assert_frame_equal(locs, locs_before)


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("shape", [(20, 20), (21, 21), (20, 21), (21, 20)])
@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, -90.0, 180.0])
def test_rotation_preserves_fractional_centre(
    quick: bool, shape: tuple[int, int], angle: float
) -> None:
    """Check exact integer-centre convention after rotation and translation."""
    yy, xx = np.mgrid[:64, :64]
    x, y = 32.4, 32.35
    frame = np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8.0)
    locs = pd.DataFrame({"x": [x], "y": [y], "frame": [0], "angle": [angle]})

    crop = construct_particle_stack(frame, np.zeros(shape), locs, quick=quick)[0]

    rows, cols = np.indices(crop.shape)
    total = crop.sum()
    assert total > 0
    centre = [(rows * crop).sum() / total, (cols * crop).sum() / total]
    np.testing.assert_allclose(
        centre, [shape[0] // 2, shape[1] // 2], atol=0.05, rtol=0
    )


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("angle", [90.0, -90.0, 180.0])
def test_even_crop_rotation_preserves_integer_centre(quick: bool, angle: float) -> None:
    """An even-sized crop should preserve its documented integer centre."""
    frame = np.zeros((64, 64))
    frame[32, 32] = 1.0
    locs = pd.DataFrame({"x": [32.0], "y": [32.0], "frame": [0], "angle": [angle]})

    crop = construct_particle_stack(frame, np.zeros((20, 20)), locs, quick=quick)[0]

    assert np.unravel_index(int(np.argmax(crop)), crop.shape) == (10, 10)


@pytest.mark.parametrize("xtra", [-0.5, 1.7, True])
def test_rejects_noninteger_border(xtra: float | bool) -> None:
    """Reject fractional and boolean border widths."""
    locs = pd.DataFrame({"x": [32.0], "y": [32.0], "frame": [0]})
    with pytest.raises(ValueError, match="xtra must be a non-negative integer"):
        construct_particle_stack(
            np.zeros((64, 64)),
            np.zeros((21, 21)),
            locs,
            xtra=xtra,  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("xtra", [0, 20])
@pytest.mark.parametrize("shape", [(20, 21), (21, 20)])
def test_rectangular_crop_rotates_about_integer_centre(
    quick: bool, xtra: int, shape: tuple[int, int]
) -> None:
    """A +90 degree rotation preserves integer-centred asymmetric landmarks."""
    frame = np.zeros((64, 64))
    frame[32, 32] = 2.0
    frame[32, 38] = 1.0
    frame[28, 30] = 0.5
    locs = _locs([(32.0, 32.0, 0.0, 90.0)])

    crop = construct_particle_stack(
        frame, np.zeros(shape), locs, quick=quick, xtra=xtra
    )[0]
    cy, cx = shape[0] // 2, shape[1] // 2
    expected = np.zeros(shape)
    expected[cy, cx] = 2.0
    expected[cy - 6, cx] = 1.0
    expected[cy + 2, cx - 4] = 0.5
    np.testing.assert_allclose(crop, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_fallback_does_not_reapply_stored_transform(quick: bool, shared: bool) -> None:
    """Fallback preserves existing particle coordinates and row order."""
    movie = np.zeros((1, 64, 64))
    movie[0, 32, 32] = 3.0
    particles = np.zeros((3, 21, 21))
    particles[0, 10, 16] = 1.0
    particles[1, 5, 8] = 2.0
    particles[1, 0, 0] = np.nan
    locs = _locs(
        [
            (32.25, 32.4, 5.0, 90.0),
            (-60.25, 32.4, 0.0, -30.0),
            (32.0, 32.0, 0.0, 180.0),
        ]
    )
    locs.index = [7, 3, 11]
    source = particles[0] if shared else particles
    with pytest.warns(RuntimeWarning, match=r"2 particle\(s\).*ids: \[7, 3\]"):
        result = construct_particle_stack(movie, source, locs, quick=quick)

    expected = np.zeros((3, 21, 21))
    expected[0] = particles[0]
    expected[1] = particles[0] if shared else np.nan_to_num(particles[1])
    expected[2, 10, 10] = 3.0
    np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("quick", ["False", 1, None])
def test_rejects_nonboolean_quick(quick: object) -> None:
    """Do not silently coerce strings or integers to booleans."""
    with pytest.raises(TypeError, match="quick must be a boolean"):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros((21, 21)),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
            quick=quick,  # type: ignore[arg-type]
        )


def test_accepts_numpy_boolean_and_integer_options() -> None:
    """NumPy scalar options are valid booleans and integers."""
    result = construct_particle_stack(
        _impulse_frame(),
        np.zeros((21, 21)),
        _locs([(30.0, 40.0, 0.0, 0.0)]),
        quick=np.bool_(True),  # type: ignore[arg-type]
        xtra=np.int64(0),  # type: ignore[arg-type]
    )
    expected = _impulse_frame((21, 21), (10, 10))
    np.testing.assert_allclose(result[0], expected, atol=1e-10, rtol=0)


@pytest.mark.parametrize("shape", [(0, 64), (64, 0), (1, 0, 64)])
def test_rejects_empty_movie_spatial_dimensions(shape: tuple[int, ...]) -> None:
    """A movie must have positive spatial dimensions."""
    with pytest.raises(ValueError, match="img spatial dimensions must be positive"):
        construct_particle_stack(
            np.zeros(shape),
            np.zeros((21, 21)),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
        )


@pytest.mark.parametrize("shape", [(0, 21), (21, 0), (1, 0, 21)])
def test_rejects_empty_particle_spatial_dimensions(shape: tuple[int, ...]) -> None:
    """Templates and particle stacks must have positive spatial dimensions."""
    with pytest.raises(
        ValueError, match="particle_images spatial dimensions must be positive"
    ):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros(shape),
            _locs([(30.0, 40.0, 0.0, 0.0)]),
        )


@pytest.mark.parametrize("column", ["x", "y", "frame", "angle"])
def test_rejects_duplicate_used_columns(column: str) -> None:
    """Each input column used by the function must be unambiguous."""
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])
    locs = pd.concat([locs, locs[[column]]], axis=1)
    with pytest.raises(ValueError, match="columns must be unique"):
        construct_particle_stack(_impulse_frame(), np.zeros((21, 21)), locs)


@pytest.mark.parametrize("angle", [np.inf, -np.inf])
def test_infinite_angles_default_to_zero(angle: float) -> None:
    """Non-finite angles use the same documented fallback as NaN angles."""
    locs = _locs([(30.0, 40.0, 0.0, angle)])
    result = construct_particle_stack(_impulse_frame(), np.zeros((21, 21)), locs)
    expected = _impulse_frame((21, 21), (10, 10))
    np.testing.assert_allclose(result[0], expected, atol=1e-10, rtol=0)


def test_large_nonnegative_frame_index_uses_fallback() -> None:
    """A frame outside the native integer range must not wrap on casting."""
    template = _impulse_frame((21, 21), (5, 8))
    locs = _locs([(30.0, 40.0, 1e30, 90.0)])
    with pytest.warns(RuntimeWarning, match="could not be cropped"):
        result = construct_particle_stack(_impulse_frame(), template, locs)
    np.testing.assert_array_equal(result[0], template)


def test_no_warning_when_every_particle_is_cropped() -> None:
    """Normal crops do not warn."""
    locs = _locs([(32.0, 32.0, 0.0, 0.0), (10.0, 50.0, 0.0, 45.0)])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        construct_particle_stack(np.zeros((64, 64)), np.zeros((21, 21)), locs)
