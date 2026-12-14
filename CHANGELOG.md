<!-- markdownlint-disable MD033 MD024-->
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Added

- `CONTRIBUTING.md` file with contributor guidelines and development workflow.
- `detector` module, a port of NanoLocz `Detector.m`:
  - `detector()` detects particles in a 2D frame or a frame-first `(N, H, W)` stack, using
    either `'Peak picker'` (local maxima of the image) or `'ccr'` (normalized
    cross-correlation against a reference image), with optional template rotation
    (`angles`), edge exclusion (`ex_edge`), half-resolution fast detection (`fastdetect`) and
    Gaussian filtering of the frames and correlation maps.
  - Returns a `pandas.DataFrame` with columns `x, y, z, correlation, frame, angle`
    (`DETECTOR_COLUMNS`). Coordinates and frame numbers are 0-based; an empty (0-row) table
    is returned when nothing is detected.
  - `limit_per_frame()` keeps the `n` highest-scoring detections in each frame (default one
    per frame; ranked by `correlation`, or by `z` for Peak picker results) and leaves the
    input table unchanged. The table index is the stable detection id, preserved when rows
    are dropped. A `UserWarning` is issued when the ranking column has the same value for
    every detection in a frame with more than `n` detections (e.g. Peak picker results
    ranked by `correlation`), since the detections kept would then be arbitrary.
- `peaks` module: `fast_peaks2d()`, a port of `Fast_peaks2D.m`, returning a `Peaks` record
  of 0-based integer `x`/`y` indices, `height` and optional `prominence`.
- `correlation` module: `normxcorr2()`, an independent implementation of MATLAB-compatible
  normalized 2D cross-correlation (`'full'` output). The result does not depend on the
  units of the input data.
- `align` module, a port of NanoLocz `align_trans.m`, `align_rot.m` and
  `align_movie.m`:
  - `align_trans()` and `align_movie()` return a `pandas.DataFrame` with columns
    `frame, dx, dy`; `align_rot()` returns `frame, angle`. Frame numbers are 0-based,
    stacks are frame-first `(frames, rows, cols)`, and an empty input returns an empty
    table with the same columns.
  - `align_trans()` and `align_rot()` compare same-shaped reference and target images;
    `align_movie()` handles a cropped reference by taking its top-left corner as
    `ref_origin=(x, y)`.
  - Method names are `'ncc'` / `'fft'` for translation and `'rotate'` / `'polar'` for
    rotation.
  - `im_to_polar()` returns the polar image as a NumPy array.
  - The public functions validate their inputs once and delegate to private, array-based
    implementations that return the frozen `Translation` / `Rotation` records.
  - `align_iterate()` iteratively aligns particle crops to a reference, rebuilding them
    from the full image through `construct_particle_stack()`, and returns the aligned
    stack, a `frame, x, y, angle` table indexed by particle id, and the final reference.
- `construct_particle_stack` module: builds particle-centred crops from an AFM image or
  movie and a detector-style localisation table. Coordinates and frame numbers are
  0-based, and the table uses named `x`, `y`, `frame` and optional `angle` columns.
  A particle that can't be cropped (outside the image, or frame out of range) gets its
  fallback image, and a `RuntimeWarning` lists the ids of those particles.
- `localize` module, a port of NanoLocz `localize.m`:
  - `localize()` refines detector-style detections in a 2D image or frame-first `(N, H, W)`
    stack using `'bilinear'`, `'bicubic'` (default), `'lanczos2'`, `'lanczos3'`, `'gaussian'`
    or `'sphere'`.
  - Returns a `pandas.DataFrame` preserving the input detection index and order. Output
    columns are `x, y` for interpolation; `x, y, sigma, amplitude` for Gaussian; and
    `x, y, radius` for sphere. Failure rows are retained with NaN values, and input frame
    indices are validated instead of being clipped.
  - Uses true Lanczos kernels, MATLAB-style upsampling geometry and the MATLAB
    `TwoDGaussFit` / nested `sumith_fit` models. The fork-only `cvcubic`/OpenCV path is not
    included. Sphere `radius` follows MATLAB's mixed upsampled-lateral/image-height
    convention and is not a physical radius in nanometres without calibration.

### Changed

- `pandas` added to the core dependencies, for tabular (detection) outputs.

### Infrastructure

- Ruff's import sorting now matches the isort hook (`combine-as-imports`, `pnanolocz` as
  first-party), so the two pre-commit hooks no longer undo each other on files with
  `import ... as ...` imports.
- The pre-commit mypy hook now installs `numpy<2.5`, whose type stubs still support the
  Python 3.11 target. numpy 2.5 stubs need Python 3.12 and failed the hook when its
  environment was built with Python 3.12.

---

## [0.1.0] - 2026-03-02

### Changed

- **Major project restructure**:

  - Renamed package from `pnanolocz_lib` → `pnanolocz`.
  - Updated source directory structure to `src/pnanolocz/`.
  - Updated all import references and entry points.

### Added

- Initial public packaging setup for PyPI using `setuptools` + `setuptools_scm`.
- Comprehensive project metadata, classifiers, dependencies, and dev tools.
- Version writing via `src/pnanolocz/_version.py`.
- Entry point integration for `playnano` filters.

---

## [0.0.4] - 2026-03-02

### Added

- (none)

### Changed

- Updated project metadata: corrected author name to "Daniel E. Rollins".
- Standardised suppression of polynomial fitting warnings using
  `RuntimeWarning` and rank-related filters, replacing direct `RankWarning`
  references across leveling modules.
- Improved consistency in author attribution within `thresholder.py`.

### Fixed

- Eliminated dependency on `numpy.polynomial.polyutils.RankWarning` to avoid
  type-checking issues and NumPy internals.

### Infrastructure

- `.markdownlint.yaml` now ignores `LICENSE` and `LICENSE.md`.
- `.pre-commit-config.yaml` now excludes the `build/` directory from Black.

## [0.0.3] - 2026-01-14

### Summary

This release moves the Python NanoLocz implementation from being functionally similar to the MATLAB reference to being
**algorithmically aligned**. It standardizes mask semantics, improves numerical parity, completes several automated
routines, and clarifies public API behavior. These changes significantly improve reproducibility, validation, and ease
of extension.

### Breaking Changes

- **Minimum Python version** is now **3.11** (3.10 support removed).
- **Thresholding & mask polarity**:
  - New public API: `apply_thresholder(img, method, limits=None, invert=False)`.
  - All thresholders now return **boolean exclusion masks** (`True = excluded`).
  - Removes prior NaN-mask and mixed-polarity behavior.
- **Leveling functions now expect exclusion masks**:
  - Leveling internally converts exclusion ↔ validity masks.
  - Fitting uses **NaN-outside** semantics.
- **MATLAB behavioral alignment changes**:
  - `level_line` only runs the *column* stage when `polyy > 0`.
  - `med_line` interprets `polyx` as a **gain** when `polyx > 0`, matching MATLAB.

### Added / Improved

#### Mask Semantics (All Modules)

- Unified boolean exclusion masks across thresholding and leveling.
- Introduced `_validity_mask` to convert public exclusion masks to internal validity masks.
- All fits and summaries use NaN-outside semantics while preserving excluded pixels.

#### Core Leveling (`level.py`)

- Polynomial fits now use **1‑based indices** and **population standard deviation (`ddof=0`)**,
  matching MATLAB `polyfit(..., mu)`.
- Reworked methods (`plane`, `line`, `med_line`, `med_line_y`, `smed_line`, `mean_plane`, `log_y`) for:
  - alignment with MATLAB gating rules,
  - explicit low-sample fallbacks,
  - validity-mask‑only fitting.
- Guarantees: `background = input - leveled` under consistent semantics.

#### Automated Routines (`level_auto.py`)

- Implemented:
  - `multi-plane-edges`
  - `multi-plane-otsu`
- Restored missing histogram passes after plane leveling.
- Added anisotropy‑gated one‑off `med_line` preconditioning.
- MATLAB‑style Gaussian histogram (`gauss1`) fitting:
  - `gauss_fit`, `gauss_peaks`, `gauss_holes`
  - Adaptive bounds computed **per frame** (documented MATLAB deviation).

#### Thresholding (`thresholder.py`)

- New dispatcher: `apply_thresholder` (returns exclusion masks).
- Expanded & clarified methods (e.g., histogram, selection, otsu, edge masks, skel masks).
- Added advanced methods:
  - `line_step` (PELT change‑point)
  - `adaptive` (Sobel + morphology + inclusive gating)

#### Region‑Weighted Leveling (`level_weighted.py`)

- Region detection uses **8‑connectivity** and **min area = floor(1% of H×W)** (MATLAB rule).
- Weights ≤2% are zeroed (not renormalized), matching MATLAB.
- Evaluations use **1‑based coordinate grids**.
- Expanded documentation and edge‑case behavior notes.

#### Documentation

- Added `CITATION.cff` for formal citation.
- Updated README with:
  - Python 3.11+ requirement,
  - new APIs,
  - improved examples.
- Updated example notebook accordingly.

#### Tooling & CI

- CI now tests Python **3.11, 3.12, 3.13**.
- Pinned `scikit-image >= 0.26, < 0.27` for stability.
- Improved pre‑commit configuration and ignore rules.
- Standardized tooling (Black, Ruff, Mypy) to **py311**.

#### Tests & Resources

- Added `tests/conftest.py` with NPZ loader fixture.
- Added AFM resource data under `tests/resources/`.

### Migration Notes

#### Thresholding

Before:

```python
mask = thresholder(img, method="otsu")  # mixed polarity, NaN masks
```

After:

```python
mask_excl = apply_thresholder(img, method="otsu")  # True = excluded
valid = ~mask_excl
```

#### Leveling

Before:

```python
leveled = apply_level_weighted(img, 1, 1, method="line", mask=valid_mask)
```

After:

```python
leveled = apply_level_weighted(img, 1, 1, method="line", mask=mask_excl)
```

#### Automated Routines

```python
out = apply_level_auto(stack, routine="multi-plane-otsu")
```

### CI Note

To ensure setuptools-scm sees tags:

```yaml
- uses: actions/checkout@v4
  with:
    fetch-depth: 0
```

---

[Unreleased]: https://github.com/derollins/Python-Nanolocz-Library/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/derollins/Python-Nanolocz-Library/releases/tag/v0.1.0
[0.0.4]: https://github.com/derollins/Python-Nanolocz-Library/releases/tag/v0.0.4
[0.0.3]: https://github.com/derollins/Python-Nanolocz-Library/releases/tag/v0.0.3
