"""Core contract tests for :mod:`pnanolocz.localize`.

These tests cover the shared validation, coordinate geometry, patch
extraction and empty-result contract.  Method-specific numerical tests are
added by the follow-up stacked PR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pnanolocz.localize import (
    _as_stack,
    _extract_patch,
    _fit_valid,
    _is_flat,
    _matlab_round,
    localize,
)

_METHODS = ("bilinear", "bicubic", "lanczos2", "lanczos3", "gaussian", "sphere")
_COLUMNS = {
    "bilinear": ["x", "y"],
    "bicubic": ["x", "y"],
    "lanczos2": ["x", "y"],
    "lanczos3": ["x", "y"],
    "gaussian": ["x", "y", "sigma", "amplitude"],
    "sphere": ["x", "y", "radius"],
}


def _frame() -> np.ndarray:
    """Return a small finite image."""
    return np.zeros((16, 16), dtype=np.float64)


def _locs(
    rows: list[tuple[float, float, float]],
    *,
    index: pd.Index | list[object] | None = None,
    extra: bool = False,
) -> pd.DataFrame:
    """Build a detector-style localization table."""
    data: dict[str, object] = {
        "x": [row[0] for row in rows],
        "y": [row[1] for row in rows],
        "frame": [row[2] for row in rows],
    }
    if extra:
        data["extra"] = list(range(len(rows)))
    return pd.DataFrame(data, index=index)


def _empty_locs(index: pd.Index | None = None) -> pd.DataFrame:
    """Return an empty localization table with the required columns."""
    return pd.DataFrame(
        {"x": [], "y": [], "frame": []},
        index=(
            pd.Index([], dtype="int64", name="detection_id") if index is None else index
        ),
    )


def test_default_method_is_bicubic_for_empty_detections() -> None:
    """The default method defines the bicubic output schema."""
    result = localize(_frame(), _empty_locs())

    assert list(result.columns) == ["x", "y"]
    assert result.empty


def test_method_names_are_case_insensitive() -> None:
    """Method names are normalized before schema selection."""
    result = localize(_frame(), _empty_locs(), method="BICUBIC")

    assert list(result.columns) == ["x", "y"]


@pytest.mark.parametrize("method", _METHODS)
def test_empty_detections_return_typed_empty_frame(method: str) -> None:
    """Empty detections return the method schema with no rows."""
    index = pd.Index([], dtype="int64", name="detection_id")
    locs = _empty_locs(index)

    result = localize(_frame(), locs, method=method)

    assert result.empty
    assert list(result.columns) == _COLUMNS[method]
    assert all(
        result[column].dtype == np.dtype(np.float64) for column in result.columns
    )
    pd.testing.assert_index_equal(result.index, index)


def test_nonempty_detections_raise_not_implemented() -> None:
    """The core stage defers numerical method branches to the stacked PR."""
    locs = _locs([(8.0, 8.0, 0.0)])

    with pytest.raises(NotImplementedError):
        localize(_frame(), locs)


def test_inputs_are_not_modified() -> None:
    """Validation does not mutate images or detection tables."""
    frame = np.zeros((8, 8), dtype=np.float64)
    frame[0, 0] = np.nan
    locs = _locs([], index=pd.Index([], name="detection_id"), extra=True)
    frame_before = frame.copy()
    locs_before = locs.copy(deep=True)

    localize(frame, locs)

    assert np.array_equal(frame, frame_before, equal_nan=True)
    pd.testing.assert_frame_equal(locs, locs_before)


@pytest.mark.parametrize(
    "shape",
    [
        (5,),
        (2, 5, 5, 1),
        (0, 5),
        (1, 0, 5),
    ],
)
def test_invalid_image_dimensions_raise(shape: tuple[int, ...]) -> None:
    """Only 2D and frame-first 3D images with spatial pixels are accepted."""
    with pytest.raises(ValueError):
        localize(np.zeros(shape, dtype=np.float64), _empty_locs())


def test_non_dataframe_locs_raise_type_error() -> None:
    """The localization table must be a pandas DataFrame."""
    with pytest.raises(TypeError, match="pandas DataFrame"):
        localize(_frame(), np.zeros((1, 3)))  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["x", "y", "frame"])
def test_missing_required_columns_raise(column: str) -> None:
    """Every required detection column is validated."""
    locs = _locs([(8.0, 8.0, 0.0)]).drop(columns=[column])

    with pytest.raises(ValueError, match="missing required columns"):
        localize(_frame(), locs)


def test_duplicate_required_columns_raise() -> None:
    """Duplicate required column names are rejected."""
    locs = pd.DataFrame(
        [[8.0, 8.0, 8.0, 0.0]],
        columns=["x", "x", "y", "frame"],
    )

    with pytest.raises(ValueError, match="unique"):
        localize(_frame(), locs)


@pytest.mark.parametrize(
    ("frame_value", "message"),
    [
        (0.5, "integer"),
        (-1.0, "non-negative"),
        (1.0, "number of frames"),
        (np.nan, "finite"),
        (np.inf, "finite"),
    ],
)
def test_invalid_frame_values_raise(frame_value: float, message: str) -> None:
    """Invalid frame indices raise rather than being clipped."""
    locs = _locs([(8.0, 8.0, frame_value)])

    with pytest.raises(ValueError, match=message):
        localize(_frame(), locs)


@pytest.mark.parametrize(
    ("x", "y"),
    [(np.nan, 8.0), (8.0, np.inf), (np.nan, np.inf)],
)
def test_nonfinite_coordinates_raise(x: float, y: float) -> None:
    """Non-finite detection coordinates are an input error."""
    locs = _locs([(x, y, 0.0)])

    with pytest.raises(ValueError, match="finite"):
        localize(_frame(), locs)


def test_non_numeric_coordinates_raise() -> None:
    """Non-numeric detection coordinates receive a clear error."""
    locs = _locs([(8.0, 8.0, 0.0)])
    locs["x"] = ["bad"]

    with pytest.raises(ValueError, match="must be numeric"):
        localize(_frame(), locs)


@pytest.mark.parametrize("method", ["not-a-method", "cvcubic"])
def test_unknown_method_raises(method: str) -> None:
    """Unsupported localization methods, including cvcubic, are rejected."""
    with pytest.raises(ValueError, match="method must be one of"):
        localize(_frame(), _empty_locs(), method=method)


@pytest.mark.parametrize("pixperfeat", [0.0, -1.0, np.nan, np.inf, "bad"])
def test_invalid_pixperfeat_raises(pixperfeat: object) -> None:
    """The pixperfeat scale must be finite and positive."""
    with pytest.raises(ValueError, match="pixperfeat"):
        localize(_frame(), _empty_locs(), method="gaussian", pixperfeat=pixperfeat)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(2.5, 3), (-2.5, -3), (2.4, 2), (-2.6, -3), (0.5, 1), (-0.5, -1)],
)
def test_matlab_round_rounds_halves_away_from_zero(value: float, expected: int) -> None:
    """The crop-centre rounding matches MATLAB ``round``."""
    assert _matlab_round(value) == expected


@pytest.mark.parametrize(
    ("width", "x", "valid"),
    [
        (2, 2, False),
        (2, 3, True),
        (2, 59, True),
        (2, 60, False),
        (3, 3, False),
        (3, 4, True),
        (3, 58, True),
        (3, 59, False),
    ],
)
def test_fit_valid_matlab_boundaries(width: int, x: int, valid: bool) -> None:
    """Fitting windows use the MATLAB margin conditions."""
    assert _fit_valid(x, 30, 64, 64, width) is valid
    assert _fit_valid(30, x, 64, 64, width) is valid


def test_is_flat_state() -> None:
    """Flat, non-finite and varying patches are classified as expected."""
    assert _is_flat(np.zeros((3, 3), dtype=np.float64))
    assert _is_flat(np.full((3, 3), np.nan, dtype=np.float64))
    assert not _is_flat(np.eye(3, dtype=np.float64))


def test_as_stack_sanitizes_nonfinite_and_promotes_2d() -> None:
    """The stack helper zeroes non-finite pixels and promotes 2D images."""
    image = np.array([[np.nan, np.inf], [-np.inf, 2.0]], dtype=np.float64)

    stack = _as_stack(image)

    assert stack.shape == (1, 2, 2)
    assert np.array_equal(stack[0], np.array([[0.0, 0.0], [0.0, 2.0]]))


def test_extract_patch_uses_centered_slices() -> None:
    """Patch extraction returns the expected square window."""
    stack = np.arange(25, dtype=np.float64).reshape(1, 5, 5)

    patch = _extract_patch(stack, 0, 2, 2, 2)

    assert patch.shape == (3, 3)
    assert np.array_equal(patch, stack[0, 1:4, 1:4])
