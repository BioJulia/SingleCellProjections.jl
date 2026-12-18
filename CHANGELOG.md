# SingleCellProjections.jl changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

* `pseudobulk` keyword `lambda` for regularized means, shrunk towards the overall mean.

### Changed

* `pseudobulk` gives the overall mean (per `new_var_covariates` combination) for empty groups, instead of 0. The result is always a dense matrix. Cached pseudobulk results are recomputed once.
* `pseudobulk` on counts, or on data from `logtransform` or `tf_idf_transform`, processes data loaded from several files one sample at a time. It caches the sums per sample, so they are reused e.g. across datasets that share a sample. Results may differ at rounding level.

### Fixed

* `pseudobulk` and `population_matrix` join IDs correctly with a `String` `delim` (e.g. `" x "`), instead of inserting one character of it at a time. Annotations built by joining values (e.g. cell IDs) are recomputed once.
* Matrix products of a blocked data matrix and a sparse matrix no longer error. This affected e.g. `pseudobulk` on counts with more than 1024 cells, or loaded from several files.
* Filtering away all observations of some, but not all, samples no longer errors when at least two samples remain.

## [0.5.5] - 2026-11-30

### Added

* `load_counts` can be given an element type, e.g. `load_counts(Float64, ...)` for non-integer counts.

### Fixed

* `pseudobulk` with `new_var_covariates` no longer errors when the variable annotations are a `DataFrame`, e.g. for a `DataMatrix` passed in directly.

## [0.5.4] - 2026-11-05

### Changed

* Support CSV.jl 1.x (in addition to 0.10).

## [0.5.3] - 2026-11-05

### Added

* `fetch!` is reexported from ReproducibleJobs.jl.

### Changed

* `tf_idf_transform` keeps the blocking of the counts matrix, instead of copying each sample into a single sparse matrix. The values are unchanged, but cached results are recomputed once.

### Fixed

* `load_counts` errors if the numbers of sample names and files differ, instead of silently using one name for all files.
* Jobs returning a `DataMatrix` error on duplicate var or obs IDs, instead of warning. E.g. loading RNA and ADT with colliding IDs; use `prefilter` to keep a single feature type.
* Clearer `load_counts` error for feature types with overlapping IDs. The job combining the var tables is recomputed once.
* `annotate_obs`, `annotate_var` and `table_leftjoin` failed when the table had the same IDs in the same order.
* `pseudobulk`, `population_matrix` and `designmatrix` (and thus e.g. `ftest`) failed for a categorical covariate with a different value for every observation.
* `ftest` and `ttest` failed on `logtransform`ed counts with more than 1024 variables. `svd` and `pca` also failed on `logtransform`ed counts with more than 1024 cells or several samples, and on `tf_idf_transform`ed counts with several samples.

## [0.5.2] - 2026-08-24

### Added

* `SCP.load_h5ad` gained a `raw` kwarg to load data from the AnnData `raw` slot (`raw/X`, `raw/var`).

## [0.5.1] - 2026-08-19

### Fixed

* Precompilation of basic workflow
* Improved kwarg handling. Supplying unused kwargs will now typically error at spec construction instead of silently changing the hash but not the computation.
* Some (uncommon) kwargs to force_layout used camelCase. These are now in snake_case. This changes the hash of `force_layout` jobs, so they will be recomputed.
* `tsne` now properly forwards kwargs to `TSne.tsne`. Previously only `max_iter` and `perplexity` had any effect and all other kwargs were silently ignored.
* `designmatrix` failed when a two-group covariate was combined with `max_categories`, since `max_categories` was passed on to all covariates regardless of type.
* Update Muon compat (used for package extension).

## [0.5.0] - 2026-08-05

### Breaking

* Complete refactoring of the interface, with focus on reproducibility. Refer to the documentation for how to use the new interface.

## [0.4.5] - 2026-06-22

### Fixed

* Update UMAP compat to version 0.3.

### Changed

* Require at least Julia 1.10 (current LTS).

## [0.4.4] - 2024-11-08

### Fixed

* Compat with SCTransform v0.3.
* Add Muon compat (used for package extension).

## [0.4.3] - 2024-11-06

### Added

* Package extension for `Muon.jl` that allows loading data from .h5ad files using the functions `create_datamatrix`, `create_var` and `create_obs`.

### Fixed

* Deprecated old `loadh5ad` function that only supported some versions of the .h5ad format.

## [0.4.2] - 2024-09-27

### Fixed

* Fix bug when merging samples with different sets of features, which sometimes could cause unsorted row values and thus sparse matrices with invalid internal representation.
* `project` now handles `kwargs` that are only needed for some of the projection steps (by simply ignoring them when not needed).

## [0.4.1] - 2024-08-27

### Added

* `local_outlier_factor`, `local_outlier_factor_table`, `local_outlier_factor_projection`, `local_outlier_factor_projection_table`

### Fixed

* Updated tutorial to reflect changes in SingleCellProjections v0.4.

## [0.4.0] - 2024-06-20

### Breaking

* DataMatrix will now always use the first column of var/obs annotations as ID. (Multiple ID columns are no longer supported.)
* `load_counts` - The default obs ID column name is now "cell_id" (was "id" before).
* `load10x` - default to using only first column (id) as unique identifier. Specify e.g. `var_id="var_id"=>["id", "feature_type"]` to merge multiple columns to create the ID.
* `load10x` - default to using first column (barcode) as unique identifier.
* `load10x` - no longer supports `copy_obs_col` kwarg.
* `set_var_id_cols!` is replaced with `set_var_id_col!` (since there is only one ID column).
* `set_obs_id_cols!` is replaced with `set_obs_id_col!` (since there is only one ID column).
* Update to SCTransform 0.2, which handles `logcellcounts` better when there are multiple modalities (e.g. RNA and antibody counts) present in the data.

### Added

* `var_counts_fraction` - Just like `var_counts_fraction!`, but not modifying the object in place.
* `var_counts_sum` and `var_counts_sum!` - For summing over selected variables. Useful for counting e.g. total RNA expression and finding number of expressed features.
* Added support for using external annotations where applicable (filter, transforms, normalization, statistical tests, var_counts_fraction!, var_counts_sum!)
* Added experimental (thus yet unexported) `Annotations` struct, that wraps a `DataFrame` with IDs in the first column, and ensures that ID remain when accessing columns. (So that the resulting object can be leftjoined to `data.obs`/`data.var`.)

### Fixed

* Add compat for weakdeps (UMAP, TSne, PrincipalMomentAnalysis).
* SVDModel now only stores `U` and `S` since `V` is not needed for projection.

## [0.3.9] - 2024-03-04

### Fixed

* Relax `===` to `==` when comparing some models. (This fixes a bug occurring when a model is saved to disk using e.g. JLD2 and the loaded again.)

## [0.3.8] - 2024-02-22

### Added

* `svd`, `force_layout` and `pma` now supports `seed` kwarg. To use it, `StableRNGs` must be loaded.

## [0.3.7] - 2023-12-19

### Fixed

* `load_counts` - You can now pass a single filename to load a single file (previously arrays were required, but the error message was confusing).

## [0.3.6] - 2023-12-15

### Added

* `local_outlier_factor!` - Compute the Local Outlier Factor (LOF) for each observation in a DataMatrix. Supports finding neighbors in a low dimensional space (e.g. after PCA or UMAP), but computing distances in a high dimensional space (e.g. after normalization).
* `local_outlier_factor_projection!` - Compute the Local Outlier Factor (LOF) for each observation in a DataMatrix. Only points in the `base` data set are considered as neighbors.

### Fixed

* `knn_adjacency_matrix` - kwarg `make_symmetric` must now be specified by the caller.


## [0.3.5] - 2023-12-12

### Added

* `pseudobulk`: function used to collapse a DataMatrix into a smaller DataMatrix by averaging over groups of observations.

### Fixed

* Add stdlib compat


## [0.3.4] - 2023-09-13

### Fixed

* Add compat with HDF5.jl v0.17

## [0.3.3] - 2023-08-16

### Fixed

* UMAP, TSne and PrincipalMomentAnalysis support now uses Package Extensions (on Julia 1.9+)
* Compat bump for SingleCell10x which should reduce loading time and memory usage when reading from .h5 files

## [0.3.2] - 2023-07-17

### Fixed

* Bug fix: Add missing method for `SCTransformModel`.

## [0.3.1] - 2023-07-17

### Added

* Float32 support: `sctransform`, `logtransform` and `tf_idf_transform` now supports an optional type argument `T` which controls the eltype of the sparse transformed matrix. By setting it to `Float32` it is possible to reduce memory usage with little impact on results, since downstream computations are still performed in `Float64` precision.

## [0.3] - 2023-06-23

### Breaking

* `normalize_matrix`: Categorical coviariates with `missing` values will now error.
* `differentialexpression`: Removed function. Differential expression is now done with `ftest`, `ttest` or `mannwhitney` instead.
* `logtransform` and `tf_idf_transform` now defaults to only keeping features with `feature_type` "Gene Expression" (if `feature_type` is present as a variable annotation).

### Added

* Statistical tests: F-test (ANOVA, Quadratic Regression, etc.), t-tests (Two-Group comparison, linear regression etc.) and MannWhitney U-test (Wilcoxon rank-sum-test).
* Support for TwoGroup covariates (also useful for `normalize_matrix`).
