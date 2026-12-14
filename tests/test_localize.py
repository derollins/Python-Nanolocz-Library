"""Tests for :mod:`pnanolocz.localize`.

The synthetic tests below exercise the public DataFrame contract and the
numerical localization stages.  MATLAB golden-fixture validation is tracked
separately and is intentionally not embedded as fabricated expected values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pnanolocz.localize import _peak_index, _resize_patch, _sphere_fit, localize

_INTERPOLATION_METHODS = ("bilinear", "bicubic", "lanczos2", "lanczos3")
_ALL_METHODS = (*_INTERPOLATION_METHODS, "gaussian", "sphere")
_COLUMNS = {
    "bilinear": ["x", "y"],
    "bicubic": ["x", "y"],
    "lanczos2": ["x", "y"],
    "lanczos3": ["x", "y"],
    "gaussian": ["x", "y", "sigma", "amplitude"],
    "sphere": ["x", "y", "radius"],
}


def _gaussian_frame(
    shape: tuple[int, int] = (64, 64),
    *,
    x: float = 20.3,
    y: float = 30.6,
    sigma_x: float = 1.5,
    sigma_y: float | None = None,
    amplitude: float = 1.0,
    background: float = 0.0,
) -> np.ndarray:
    """Return a 2D frame with a Gaussian feature at ``(x, y)``."""
    sy = sigma_x if sigma_y is None else sigma_y
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    values = amplitude * np.exp(
        -((xx - x) ** 2 / (2.0 * sigma_x**2) + (yy - y) ** 2 / (2.0 * sy**2))
    )
    return np.asarray(background + values, dtype=np.float64)


def _stack(frames: list[np.ndarray]) -> np.ndarray:
    """Stack frames in frame-first order."""
    return np.stack(frames)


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


def _expected_columns(method: str) -> list[str]:
    """Return the documented output columns for ``method``."""
    return _COLUMNS[method]


def test_default_method_is_bicubic_and_method_is_case_insensitive() -> None:
    """The default method is bicubic; method names are case-insensitive."""
    frame = _gaussian_frame()
    locs = _locs([(20.3, 30.6, 0)], index=[7])

    default = localize(frame, locs)
    explicit = localize(frame, locs, method="bicubic")
    upper = localize(frame, locs, method="BICUBIC")

    pd.testing.assert_frame_equal(default, explicit)
    pd.testing.assert_frame_equal(explicit, upper)
    assert list(default.columns) == ["x", "y"]
    assert default.index.tolist() == [7]


def test_localize_exposes_version() -> None:
    """The public entry point carries a version attribute."""
    assert localize.__version__ == "0.1.0"


@pytest.mark.parametrize("method", _INTERPOLATION_METHODS)
@pytest.mark.parametrize("center", [(20.3, 30.6), (40.7, 25.2)])
def test_interpolation_recovers_subpixel_peak(
    method: str,
    center: tuple[float, float],
) -> None:
    """Every interpolation method recovers a known subpixel peak."""
    x, y = center
    frame = _gaussian_frame(x=x, y=y)
    locs = _locs([(x, y, 0)], index=[3])

    result = localize(frame, locs, method=method)

    tolerance = 0.45 if method == "bilinear" else 0.15
    assert result.loc[3, "x"] == pytest.approx(x, abs=tolerance)
    assert result.loc[3, "y"] == pytest.approx(y, abs=tolerance)


@pytest.mark.parametrize("method", _ALL_METHODS)
def test_output_schema_and_index_are_preserved(method: str) -> None:
    """Output columns, dtypes, index and extra-column handling are contractual."""
    frame = _gaussian_frame()
    locs = _locs(
        [(20.3, 30.6, 0)], index=pd.Index([3], name="detection_id"), extra=True
    )
    before = locs.copy(deep=True)

    result = localize(frame, locs, method=method)

    assert list(result.columns) == _expected_columns(method)
    pd.testing.assert_index_equal(result.index, locs.index)
    assert result.index.name == "detection_id"
    assert all(
        result[column].dtype == np.dtype(np.float64) for column in result.columns
    )
    assert "extra" not in result.columns
    pd.testing.assert_frame_equal(locs, before)


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([3, 5, 9], name="detection_id"),
        pd.Index([5, 5, 9]),
        pd.Index(["a", "b", "c"]),
    ],
)
def test_nonstandard_index_is_preserved(index: pd.Index) -> None:
    """Named, duplicate and non-integer detection indices are preserved."""
    stack = _stack([_gaussian_frame() for _ in range(3)])
    locs = _locs(
        [(20.3, 30.6, 0), (20.3, 30.6, 1), (20.3, 30.6, 2)],
        index=index,
    )

    result = localize(stack, locs, method="bicubic")

    pd.testing.assert_index_equal(result.index, index)
    assert len(result) == len(index)


@pytest.mark.parametrize("method", _ALL_METHODS)
def test_empty_detections_return_typed_empty_frame(method: str) -> None:
    """Empty detections return the method schema with no rows."""
    frame = _gaussian_frame()
    index = pd.Index([], dtype="int64", name="detection_id")
    locs = pd.DataFrame(
        {"x": [], "y": [], "frame": []},
        index=index,
    )

    result = localize(frame, locs, method=method)

    assert result.empty
    assert list(result.columns) == _expected_columns(method)
    assert all(
        result[column].dtype == np.dtype(np.float64) for column in result.columns
    )
    pd.testing.assert_index_equal(result.index, index)


def test_shuffled_rows_produce_same_per_detection_results() -> None:
    """Shuffling detections changes only row order, not per-index results."""
    stack = _stack(
        [
            _gaussian_frame(x=15.4, y=20.6),
            _gaussian_frame(x=40.2, y=25.7),
        ]
    )
    locs = _locs(
        [(15.4, 20.6, 0), (40.2, 25.7, 1)],
        index=[10, 20],
    )
    shuffled = locs.iloc[[1, 0]]

    expected = localize(stack, locs, method="gaussian")
    actual = localize(stack, shuffled, method="gaussian")

    pd.testing.assert_frame_equal(actual.sort_index(), expected.sort_index())


def test_inputs_are_not_modified() -> None:
    """Public localization does not mutate images or detection tables."""
    frame = _gaussian_frame()
    frame[0, 0] = np.nan
    locs = _locs([(20.3, 30.6, 0), (-10.0, 30.0, 0)], index=[1, 2], extra=True)
    frame_before = frame.copy()
    locs_before = locs.copy(deep=True)

    localize(frame, locs, method="bicubic")

    assert np.array_equal(frame, frame_before, equal_nan=True)
    pd.testing.assert_frame_equal(locs, locs_before)


def test_nonfinite_image_pixels_are_treated_as_zero() -> None:
    """Non-finite image pixels are sanitized as in the other image modules."""
    frame = _gaussian_frame()
    frame[0, 0] = np.nan
    frame[1, 1] = np.inf
    locs = _locs([(20.3, 30.6, 0)], index=[4])
    sanitized = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0)

    result = localize(frame, locs, method="bicubic")
    expected = localize(sanitized, locs, method="bicubic")

    pd.testing.assert_frame_equal(result, expected)
    assert np.isfinite(result.loc[4, ["x", "y"]]).all()


def test_interpolation_handles_nonsquare_frames() -> None:
    """A non-square image keeps the x-column/y-row convention."""
    frame = _gaussian_frame(shape=(48, 64), x=40.3, y=20.6)
    locs = _locs([(40.3, 20.6, 0)], index=[1])

    result = localize(frame, locs, method="bicubic")

    assert result.loc[1, "x"] == pytest.approx(40.3, abs=0.2)
    assert result.loc[1, "y"] == pytest.approx(20.6, abs=0.2)


def test_last_frame_index_is_used() -> None:
    """Detections in the last frame use the last frame, not frame zero."""
    stack = _stack(
        [
            _gaussian_frame(x=12.0, y=12.0),
            _gaussian_frame(x=25.0, y=25.0),
            _gaussian_frame(x=40.3, y=30.6),
        ]
    )
    locs = _locs([(40.3, 30.6, 2)], index=[9])

    result = localize(stack, locs, method="bicubic")

    assert result.loc[9, "x"] == pytest.approx(40.3, abs=0.2)
    assert result.loc[9, "y"] == pytest.approx(30.6, abs=0.2)


@pytest.mark.parametrize(
    ("x", "y", "finite"),
    [
        (1.0, 30.0, False),
        (2.0, 30.0, True),
        (60.0, 30.0, True),
        (61.0, 30.0, False),
        (30.0, 1.0, False),
        (30.0, 2.0, True),
        (30.0, 60.0, True),
        (30.0, 61.0, False),
    ],
)
def test_interpolation_matlab_boundary_conditions(
    x: float,
    y: float,
    finite: bool,
) -> None:
    """Interpolation uses the exact MATLAB crop validity conditions."""
    frame = _gaussian_frame(x=x, y=y)
    locs = _locs([(x, y, 0)], index=[1])

    result = localize(frame, locs, method="bicubic")

    assert bool(np.isfinite(result.loc[1, "x"])) is finite
    assert bool(np.isfinite(result.loc[1, "y"])) is finite


@pytest.mark.parametrize(
    ("x", "finite"),
    [(3.0, False), (4.0, True), (58.0, True), (59.0, False)],
)
def test_gaussian_matlab_boundary_conditions(x: float, finite: bool) -> None:
    """Gaussian fitting uses the exact MATLAB crop margin conditions."""
    frame = _gaussian_frame(x=x, y=30.0, sigma_x=0.8, background=0.0)
    locs = _locs([(x, 30.0, 0)], index=[1])

    result = localize(frame, locs, method="gaussian")

    assert bool(np.isfinite(result.loc[1, "x"])) is finite


@pytest.mark.parametrize(
    ("x", "finite"),
    [(2.0, False), (3.0, True), (59.0, True), (60.0, False)],
)
def test_gaussian_small_feature_window_and_boundary(x: float, finite: bool) -> None:
    """Pixperfeat below 0.75 selects the 3x3 window and its margin."""
    frame = _gaussian_frame(x=x, y=30.0, sigma_x=0.8, background=0.0)
    locs = _locs([(x, 30.0, 0)], index=[1])

    result = localize(frame, locs, method="gaussian", pixperfeat=0.5)

    assert bool(np.isfinite(result.loc[1, "x"])) is finite


def test_failed_detection_retains_index_and_does_not_corrupt_others() -> None:
    """A failed crop produces NaNs without dropping or shifting other rows."""
    frame = _gaussian_frame()
    locs = _locs(
        [(20.3, 30.6, 0), (-10.0, 30.0, 0)],
        index=[5, 9],
    )

    result = localize(frame, locs, method="bicubic")
    valid_only = localize(frame, locs.iloc[[0]], method="bicubic")

    assert result.loc[9, ["x", "y"]].isna().all()
    assert result.loc[5, "x"] == pytest.approx(valid_only.loc[5, "x"])
    assert result.loc[5, "y"] == pytest.approx(valid_only.loc[5, "y"])


@pytest.mark.parametrize("method", _ALL_METHODS)
def test_flat_image_produces_nan(method: str) -> None:
    """A flat crop has no localizable maximum and returns NaNs."""
    frame = np.zeros((64, 64), dtype=np.float64)
    locs = _locs([(30.0, 30.0, 0)], index=[2])

    result = localize(frame, locs, method=method)

    assert result.loc[2].isna().all()


def test_peak_tie_breaking_matches_matlab_column_order() -> None:
    """The first tied maximum in MATLAB column-major order is selected."""
    patch = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)

    assert _peak_index(patch) == (1, 0)


def test_lanczos_methods_do_not_alias_bicubic() -> None:
    """Lanczos2 and Lanczos3 use their own kernels, not the cubic branch."""
    patch = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    bicubic = _resize_patch(patch, 10.0, "bicubic")
    lanczos2 = _resize_patch(patch, 10.0, "lanczos2")
    lanczos3 = _resize_patch(patch, 10.0, "lanczos3")

    assert not np.allclose(lanczos2, bicubic)
    assert not np.allclose(lanczos3, bicubic)
    assert not np.allclose(lanczos2, lanczos3)


@pytest.mark.parametrize("sigma", [0.8, 1.0])
@pytest.mark.parametrize("background", [0.0, 5.0])
def test_gaussian_recovers_isotropic_parameters(
    sigma: float,
    background: float,
) -> None:
    """Gaussian localization recovers centre, width and amplitude."""
    frame = _gaussian_frame(
        x=20.3,
        y=30.6,
        sigma_x=sigma,
        amplitude=3.0,
        background=background,
    )
    locs = _locs([(20.3, 30.6, 0)], index=[6])

    result = localize(frame, locs, method="gaussian")

    assert result.loc[6, "x"] == pytest.approx(20.3, abs=0.05)
    assert result.loc[6, "y"] == pytest.approx(30.6, abs=0.05)
    assert result.loc[6, "sigma"] == pytest.approx(sigma, abs=0.05)
    assert result.loc[6, "amplitude"] == pytest.approx(3.0, abs=0.05)


def test_gaussian_reports_mean_anisotropic_width() -> None:
    """The reported Gaussian width is the mean of sigma_x and sigma_y."""
    frame = _gaussian_frame(
        x=20.3,
        y=30.6,
        sigma_x=0.8,
        sigma_y=1.2,
        amplitude=3.0,
    )
    locs = _locs([(20.3, 30.6, 0)], index=[6])

    result = localize(frame, locs, method="gaussian")

    assert result.loc[6, "sigma"] == pytest.approx(1.0, abs=0.05)
    assert result.loc[6, "x"] == pytest.approx(20.3, abs=0.05)
    assert result.loc[6, "y"] == pytest.approx(30.6, abs=0.05)


def test_gaussian_failed_fit_returns_nan_not_initial_guess() -> None:
    """A bound-limited fit is a failure, not a plausible initial guess."""
    frame = _gaussian_frame(x=20.3, y=30.6, sigma_x=0.2, amplitude=3.0)
    locs = _locs([(20.3, 30.6, 0)], index=[8])

    result = localize(frame, locs, method="gaussian")

    assert result.loc[8].isna().all()


def test_sphere_fit_recovers_exact_sphere() -> None:
    """The algebraic sphere fit recovers a known sphere on exact samples."""
    rr, cc = np.indices((15, 15))
    x = cc.ravel().astype(np.float64) + 1.0
    y = rr.ravel().astype(np.float64) + 1.0
    center = 8.0
    radius = 20.0
    z = np.sqrt(radius**2 - (x - center) ** 2 - (y - center) ** 2)

    fit = _sphere_fit(x, y, z)

    assert fit is not None
    assert fit.x == pytest.approx(center)
    assert fit.y == pytest.approx(center)
    assert fit.radius == pytest.approx(radius)


def test_sphere_public_recovers_center_and_approximate_radius() -> None:
    """Public sphere localization returns the centre and a sphere radius."""
    output_coords = np.array([2.0, 5.0, 8.0, 11.0, 14.0])
    xx, yy = np.meshgrid(output_coords, output_coords)
    radius = 10.0
    z_patch = np.sqrt(radius**2 - (xx - 8.0) ** 2 - (yy - 8.0) ** 2)
    frame = np.zeros((64, 64), dtype=np.float64)
    frame[30:35, 30:35] = z_patch
    locs = _locs([(32.0, 32.0, 0)], index=[11])

    result = localize(frame, locs, method="sphere")

    assert result.loc[11, "x"] == pytest.approx(32.0, abs=0.05)
    assert result.loc[11, "y"] == pytest.approx(32.0, abs=0.05)
    assert result.loc[11, "radius"] == pytest.approx(radius, rel=0.2)


def test_sphere_fit_rejects_degenerate_surfaces() -> None:
    """Planar/degenerate surfaces do not produce a spurious sphere."""
    rr, cc = np.indices((15, 15))
    x = cc.ravel().astype(np.float64) + 1.0
    y = rr.ravel().astype(np.float64) + 1.0
    zeros = np.zeros(x.size, dtype=np.float64)
    plane = x + y

    assert _sphere_fit(x, y, zeros) is None
    assert _sphere_fit(x, y, plane) is None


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
    locs = _locs([(2.0, 2.0, 0)], index=[1])

    with pytest.raises(ValueError):
        localize(np.zeros(shape, dtype=np.float64), locs)


def test_non_dataframe_locs_raise_type_error() -> None:
    """The localization table must be a pandas DataFrame."""
    frame = _gaussian_frame()
    with pytest.raises(TypeError, match="pandas DataFrame"):
        localize(frame, np.zeros((1, 3)))  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["x", "y", "frame"])
def test_missing_required_columns_raise(column: str) -> None:
    """Every required detection column is validated."""
    frame = _gaussian_frame()
    locs = _locs([(20.3, 30.6, 0)]).drop(columns=[column])

    with pytest.raises(ValueError, match="missing required columns"):
        localize(frame, locs)


def test_duplicate_required_columns_raise() -> None:
    """Duplicate required column names are rejected."""
    frame = _gaussian_frame()
    locs = pd.DataFrame(
        [[20.3, 20.3, 30.6, 0]],
        columns=["x", "x", "y", "frame"],
    )

    with pytest.raises(ValueError, match="unique"):
        localize(frame, locs)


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
    frame = _gaussian_frame()
    locs = _locs([(20.3, 30.6, frame_value)])

    with pytest.raises(ValueError, match=message):
        localize(frame, locs)


@pytest.mark.parametrize(
    ("x", "y"),
    [(np.nan, 30.0), (20.0, np.inf), (np.nan, np.inf)],
)
def test_nonfinite_coordinates_raise(x: float, y: float) -> None:
    """Non-finite detection coordinates are an input error."""
    frame = _gaussian_frame()
    locs = _locs([(x, y, 0)])

    with pytest.raises(ValueError, match="finite"):
        localize(frame, locs)


@pytest.mark.parametrize("method", ["not-a-method", "cvcubic"])
def test_unknown_method_raises(method: str) -> None:
    """Unsupported localization methods, including cvcubic, are rejected."""
    frame = _gaussian_frame()
    locs = _locs([(20.3, 30.6, 0)])

    with pytest.raises(ValueError, match="method must be one of"):
        localize(frame, locs, method=method)


@pytest.mark.parametrize("pixperfeat", [0.0, -1.0, np.nan, np.inf])
def test_invalid_pixperfeat_raises(pixperfeat: float) -> None:
    """The pixperfeat scale must be finite and positive."""
    frame = _gaussian_frame()
    locs = _locs([(20.3, 30.6, 0)])

    with pytest.raises(ValueError, match="pixperfeat"):
        localize(frame, locs, method="gaussian", pixperfeat=pixperfeat)
