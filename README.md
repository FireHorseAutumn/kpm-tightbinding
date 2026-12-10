# kpm-tightbinding

Diagonalizing a large Hamiltonian gives its energy levels directly, but the cost grows quickly with lattice size. The Kernel Polynomial Method, or KPM, instead estimates a density of states from Chebyshev moments of a sparse Hamiltonian. It trades a full eigensolve for repeated sparse matrix-vector products.

This repository implements KPM for a two-dimensional square-lattice tight-binding model. It includes exact diagonalization on small lattices, a stochastic CPU implementation, and naive and fused CUDA kernels. The measured GPU paths use hand-written kernels; Eigen is only an independent host reference.

## What fusion changes

The naive GPU iteration computes a sparse matrix-vector product, writes an intermediate vector, and reads it back in the recurrence step. The fused kernel applies the recurrence before leaving the kernel, so that intermediate never reaches global memory.

For FP64, the analytic traffic per moment is `matrix + 56n` bytes for the naive path and `matrix + 40n` bytes for the fused path. At `L=512`, Nsight measured a **4.21 MB** L2-traffic saving per moment, matching one avoided vector write and reread: `2 x 2.097 MB`.

Selected FP64 medians from an RTX 5060 Laptop, using 1,000 moments and four random vectors:

| Lattice `L` | Sites `N` | Naive time / moment | Fused time / moment | Naive / fused time |
|--:|--:|--:|--:|--:|
| 16 | 256 | 7.28 us | 4.82 us | 1.51x |
| 64 | 4,096 | 7.24 us | 4.82 us | 1.50x |
| 256 | 65,536 | 17.39 us | 16.21 us | 1.07x |
| 512 | 262,144 | 55.15 us | 54.14 us | 1.02x |

The small-size win is clear in this sweep. **The large-size ratio is not stable across runs.** Another sweep recorded an `L=256` reversal at `0.84x`, and a cold-start run made small-size times roughly four times larger while the memory baseline stayed unchanged. The complete tables and repetition ranges are in [docs/RUNGS.md](docs/RUNGS.md); raw data are in [`data/kpm_gpu_bench.json`](data/kpm_gpu_bench.json).

## Numerical checks

- Exact diagonalization at `L=8..14` checks spectral bounds, zero trace, bipartite symmetry, and the analytic minimum eigenvalue.
- With fixed seeds, FP64 GPU moments match CPU moments to `1.1e-16` in the infinity norm.
- At `L=14`, 1,000 moments and 32 random vectors, the reconstructed DOS integrates to `0.9999996`.
- CTest has two test targets, including the analytic memory-traffic regression.

The stochastic histogram tolerance is a regression bound, not an exact-diagonalization error estimate. Cache effects can make effective bandwidth exceed the measured `347.9 GB/s` triad baseline; that does not mean the DRAM link exceeded its physical bandwidth.

## Build and test

Requires CMake, Ninja, a CUDA toolchain, and Eigen3.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The core implementation is in `src/`, numerical tests are in `tests/`, and timing drivers are in `benchmarks/`. Plotting tools and recorded outputs are in `tools/` and `data/`.

## Documentation

- [docs/KPM.md](docs/KPM.md): lattice, Chebyshev recurrence, reconstruction, and traffic model.
- [docs/R7_WRITEUP.md](docs/R7_WRITEUP.md): technical report.
- [docs/RUNGS.md](docs/RUNGS.md): full numerical record, all GPU tables, unstable results, and portability work.
- [r5_hip/README.md](r5_hip/README.md) and [r6_amd/README.md](r6_amd/README.md): HIP compilation and Radeon-specific results. They do not establish MI300X runtime correctness or performance.
