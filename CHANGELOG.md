# Changelog

## 0.4.3 (2026-12-16)

Changes since `0.4.2`.

### Fixed

- `st_matmul_batched` reports a failed batch GEMM on its OpenMP path instead of returning success.
- `sm_apply_gelu_erf`: NaN input no longer reaches an undefined float-to-int conversion in the exp polynomial; the NaN check works on the bits, so it survives `-ffinite-math-only`.
- `sm_sum_rows_into` reads the input shape before resizing the output, so `out` may be the input matrix itself.

### Tests

- ReLU keeps NaN on every backend (`sm_apply_relu`, `st_apply_relu`; Accelerate and the C loop), `sm_apply_gelu_erf` keeps NaN and infinities.
- Fix a leaked tensor and a no-op assertion in `test_st_matmul_batched_rejects_bad_input`.

## 0.4.2 (2026-12-16)

Changes since `0.4.1`.

### Added

- `sm_softmax_backward`: in-place row-wise softmax backward pass (Jacobian-vector product, row dot product in double).
- `sm_sum_rows_into`: column sums into a caller-provided `1 x cols` buffer, for bias gradients without allocation.

### Changed

- Convolution GEMM path: 3x3 stride-1 pad-1 patches inside the image are copied row by row in im2col, and large outputs (at least 8192 positions and 128 channels) are written back in spatial tiles.
- `sm_apply_gelu_erf` uses a vectorizable erf polynomial (absolute error below 3e-7) instead of libm's `erff`; results stay independent of the OpenMP thread count.

### Fixed

- Sparse random generation selects the requested number of distinct positions, keeps seed zero deterministic, and returns nonzero values.
- Align convolution workspace buffers and cover workspace growth against the reference backend.
- `st_matmul_batched` documentation: operands may have any rank from 2 up to `ST_MAX_DIMS`, not only up to 4.

## 0.4.1

Changes since `0.4.0`.

### Changed

- Batch the convolution GEMM path's im2col, GEMM, and output scatter across the full batch.

### Fixed

- Check convolution GEMM batch-buffer sizes for overflow before allocation.
- Exercise multi-image batches in the convolution GEMM regression test.

## 0.4.0

Changes since `v0.3.1`.

### Added

- Vector modules for float/double, strided views, sparse vectors, geometry, and vector/tensor bridges.
- Flat-buffer SGD, momentum, RMSProp, Adam, and gradient norm clipping kernels.
- Shared NN activation/backward kernels, fused GEMM + bias + activation, and row/loss kernels.
- Tensor storage abstraction, Metal buffer support, and f32/bf16 conversion utilities.
- Interpreter kernels: broadcast binary arithmetic, LayerNorm, ReduceMax, batched matmul, gather, and materializing permute.
- IEEE binary16 scalar/bulk conversion helpers.
- GPU-resident matrix GEMM streams/plans and reproducible benchmark sources.

### Changed / migration

- SuiteSparse is no longer a library or build dependency. Sparse matrices continue to use COO with a lazy CSR row cache.
- Removed `dms_to_cs`, `dms_from_cs`, and `cs_to_dms`, and the CSparse cache fields in `DoubleSparseMatrix`. Code accessing those APIs/fields must migrate; recompile consumers.
- Matrix/tensor conversions now live in `st_convert.h` and `//app/tensor:st`, rather than `m_convert.h`. `st_from_sm` creates a rank-2 `[rows, cols]` tensor; `sm_from_st` requires a rank-2 f32 tensor.
- Tensor implementation files are grouped into core, backend, runtime, and operation directories. Depend on public Bazel targets rather than source paths.
- Bazel version and module lockfile are included for reproducible dependency resolution. Linux OpenBLAS remains a system installation.

### Fixed during release preparation

- Produce ordinary Linux object archives rather than forcing LLVM LTO; check system-linker consumption and choose the platform archive bundler.
- Link separately packaged LAPACKE on Linux and preserve NN-kernel NaN/thread semantics under optimized builds.

- Exercise actual OpenMP branches in interpreter thread-comparison tests and remove an unmatched floating-point pragma.
- Reject size overflows before gather/permute byte copies; validate permutation indices before shape access; preserve arbitrary unaligned byte payloads.
- Remove stale SuiteSparse and local HDF5 wiring, obsolete vendor build wrappers, and benchmark targets whose sources were not published.
- Include the MPS benchmark helper header in the source release and exclude local experiments from Bazel discovery.
- Install transitive library archives and required external headers; include tensor artifacts on macOS; use portable macOS/Linux install flags.
- Add macOS/Ubuntu CI coverage with standard/bundle installation consumer checks.
- Repair CI test discovery and document the platform boundaries and new API entrypoints.
