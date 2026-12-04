"""Tests for :mod:`pnanolocz.construct_particle_stack`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pnanolocz.construct_particle_stack import construct_particle_stack


def _locs(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a detector-style localisation table."""
    return pd.DataFrame(rows, columns=["x", "y", "frame", "angle"])


def _impulse_frame(
    shape: tuple[int, int] = (64, 64),
    center: tuple[int, int] = (40, 30),
) -> np.ndarray:
    """Return a frame with a single bright pixel at ``center`` (row, col)."""
    frame = np.zeros(shape, dtype=np.float64)
    frame[center] = 1.0
    return frame


def _gaussian_frame(
    shape: tuple[int, int] = (64, 64),
    center: tuple[float, float] = (40.3, 30.6),
) -> np.ndarray:
    """Return a frame with a Gaussian particle at a sub-pixel centre."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    return np.exp(-((yy - center[0]) ** 2 + (xx - center[1]) ** 2) / (2.0 * 1.5**2))


def _centre_of_mass(image: np.ndarray) -> tuple[float, float]:
    """Return the (row, col) centre of mass of an image."""
    yy, xx = np.indices(image.shape, dtype=np.float64)
    total = float(image.sum())
    return float((yy * image).sum() / total), float((xx * image).sum() / total)


def test_centres_odd_crop_zero_based() -> None:
    """A particle at (x=30, y=40) lands at (10, 10) in a 21x21 crop."""
    frame = _impulse_frame(center=(40, 30))
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    result = construct_particle_stack(frame, np.zeros((1, 21, 21)), locs, xtra=0)

    row, col = np.unravel_index(int(np.argmax(result[0])), result[0].shape)
    assert (int(row), int(col)) == (10, 10)


def test_centres_odd_crop_with_extra_border() -> None:
    """The default extra border does not move the particle off centre."""
    frame = _impulse_frame(center=(40, 30))
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    result = construct_particle_stack(frame, np.zeros((1, 21, 21)), locs)

    row, col = np.unravel_index(int(np.argmax(result[0])), result[0].shape)
    assert (int(row), int(col)) == (10, 10)


def test_centres_even_crop() -> None:
    """An even-sized crop also centres on index rows // 2."""
    frame = _impulse_frame(center=(30, 20))
    locs = _locs([(20.0, 30.0, 0.0, 0.0)])

    result = construct_particle_stack(frame, np.zeros((1, 20, 20)), locs, xtra=0)

    row, col = np.unravel_index(int(np.argmax(result[0])), result[0].shape)
    assert (int(row), int(col)) == (10, 10)


def test_subpixel_centres() -> None:
    """Fractional coordinates are applied as a sub-pixel shift."""
    frame = _gaussian_frame(center=(40.3, 30.6))
    locs = _locs([(30.6, 40.3, 0.0, 0.0)])

    result = construct_particle_stack(frame, np.zeros((1, 21, 21)), locs, xtra=20)

    row, col = _centre_of_mass(result[0])
    assert row == pytest.approx(10.0, abs=0.2)
    assert col == pytest.approx(10.0, abs=0.2)


def test_uses_named_dataframe_columns() -> None:
    """Only the named columns matter, not their position."""
    frame = _impulse_frame(center=(40, 30))
    locs = pd.DataFrame(
        {"frame": [0.0], "angle": [0.0], "y": [40.0], "x": [30.0], "extra": [1.0]}
    )

    result = construct_particle_stack(frame, np.zeros((1, 21, 21)), locs, xtra=0)

    row, col = np.unravel_index(int(np.argmax(result[0])), result[0].shape)
    assert (int(row), int(col)) == (10, 10)


def test_missing_columns_raise() -> None:
    """Required x/y/frame columns are validated."""
    locs = pd.DataFrame({"x": [30.0], "frame": [0.0]})

    with pytest.raises(ValueError, match="missing required columns"):
        construct_particle_stack(_impulse_frame(), np.zeros((1, 21, 21)), locs)


def test_rejects_non_dataframe() -> None:
    """The localisation table must be a DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        construct_particle_stack(
            _impulse_frame(),
            np.zeros((1, 21, 21)),
            np.zeros((1, 8)),
        )


def test_locs_length_mismatch_raises() -> None:
    """The number of rows must match the particle images."""
    locs = _locs([(30.0, 40.0, 0.0, 0.0)])

    with pytest.raises(ValueError, match="rows must match"):
        construct_particle_stack(_impulse_frame(), np.zeros((2, 21, 21)), locs)


@pytest.mark.parametrize(
    ("frame_value", "message"),
    [
        (np.nan, "must be finite"),
        (1.5, "must be an integer"),
        (-1.0, "must be non-negative"),
    ],
)
def test_rejects_bad_frame(frame_value: float, message: str) -> None:
    """Frame indices must be finite, integer and non-negative."""
    locs = _locs([(30.0, 40.0, frame_value, 0.0)])

    with pytest.raises(ValueError, match=message):
        construct_particle_stack(_impulse_frame(), np.zeros((1, 21, 21)), locs)


def test_empty_locs_returns_empty_stack() -> None:
    """No localisations gives a 0-particle stack with the crop shape."""
    locs = _locs([])

    result = construct_particle_stack(
        _impulse_frame(),
        np.zeros((0, 21, 21)),
        locs,
    )

    assert result.shape == (0, 21, 21)


def test_2d_particle_image_returns_3d() -> None:
    """A 2D particle image is one particle but the result stays 3D."""
    locs = _locs([(32.0, 32.0, 0.0, 0.0)])

    result = construct_particle_stack(
        _impulse_frame(center=(32, 32)),
        np.zeros((21, 21)),
        locs,
    )

    assert result.shape == (1, 21, 21)


def test_rotates_by_stored_angle() -> None:
    """The stored angle changes the crop orientation."""
    frame = np.zeros((64, 64), dtype=np.float64)
    frame[30:52, 34:41] = 1.0
    frame[46:52, 34:62] = 0.8
    frame[20:26, 52:58] = 0.6

    particle = np.zeros((21, 21), dtype=np.float64)
    particle[5:15, 8:12] = 1.0
    particle[14:18, 12:19] = 0.5

    locs0 = _locs([(32.0, 32.0, 0.0, 0.0)])
    locs90 = _locs([(32.0, 32.0, 0.0, 90.0)])

    zero = construct_particle_stack(frame, particle, locs0)
    rotated = construct_particle_stack(frame, particle, locs90)

    assert zero.shape == rotated.shape == (1, 21, 21)
    assert not np.allclose(zero, rotated)


def test_out_of_range_frame_falls_back() -> None:
    """A frame outside the movie falls back to the particle image."""
    frame = _impulse_frame(center=(40, 30))
    particle = np.ones((21, 21), dtype=np.float64)
    locs = _locs([(30.0, 40.0, 5.0, 0.0)])

    result = construct_particle_stack(frame, particle, locs, xtra=0)

    assert result.shape == (1, 21, 21)
    assert np.isfinite(result).all()


def test_quick_branch_keeps_shape() -> None:
    """The quick transform branch returns the same crop shape."""
    frame = _gaussian_frame()
    locs = _locs([(30.6, 40.3, 0.0, 15.0)])

    result = construct_particle_stack(frame, np.zeros((1, 21, 21)), locs, quick=True)

    assert result.shape == (1, 21, 21)
