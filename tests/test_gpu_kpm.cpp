// GPU moments must match the CPU KPM result for the same seed and random
// vectors. The FP64 SpMV uses the CPU per-row accumulation order, so only
// the <r|t_n> reduction order differs. FP32 uses a separate tolerance.

#include "kpm/kpm.hpp"
#include "kpm/kpm_gpu.hpp"
#include "kpm/lattice.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* name, const std::string& detail) {
  std::printf("[%s] %s: %s\n", ok ? "pass" : "FAIL", name, detail.c_str());
  if (!ok)
    ++failures;
}

double linf_diff(const std::vector<double>& x, const std::vector<double>& y) {
  double worst = 0.0;
  for (size_t i = 0; i < x.size(); ++i)
    worst = std::max(worst, std::abs(x[i] - y[i]));
  return worst;
}

} // namespace

int main() {
  char buf[256];
  try {
    std::printf("device: %s\n", kpm::gpu_device_name().c_str());

    // ---------- L=14, n_cheb=1000, R=32 (matches the R2 CPU run) ----------
    const kpm::CsrMatrix H = kpm::square_lattice(14);
    const kpm::KpmParams p; // defaults: n_cheb=1000, R=32, a=4.04, b=0, seed

    const double matrix64 = H.nnz() * 12.0 + 4.0 * (H.n + 1);
    const double matrix32 = H.nnz() * 8.0 + 4.0 * (H.n + 1);
    const bool traffic_ok =
        kpm::naive_bytes_per_moment(H.nnz(), H.n, 8) == matrix64 + 56.0 * H.n &&
        kpm::fused_bytes_per_moment(H.nnz(), H.n, 8) == matrix64 + 40.0 * H.n &&
        kpm::naive_bytes_per_moment(H.nnz(), H.n, 4) == matrix32 + 28.0 * H.n &&
        kpm::fused_bytes_per_moment(H.nnz(), H.n, 4) == matrix32 + 20.0 * H.n;
    check(traffic_ok, "R3/R4 analytic traffic model coefficients",
          "FP64: naive matrix+56n, fused matrix+40n; FP32: naive matrix+28n, fused matrix+20n");

    // The GPU entry points must enforce the same KpmParams contract as the
    // CPU path. Unchecked, n_cheb = 0 writes one scalar past the mu_dev
    // allocation (sized n_cheb + 1) and n_random = 0 returns NaN moments.
    const auto throws_invalid = [&H](kpm::KpmParams q) {
      try {
        kpm::chebyshev_moments_gpu(H, q, kpm::GpuKernelMode::Fused);
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    kpm::KpmParams bad;
    bad.n_cheb = 0;
    check(throws_invalid(bad), "GPU rejects n_cheb = 0",
          "expect invalid_argument");
    bad = kpm::KpmParams{};
    bad.n_random = 0;
    check(throws_invalid(bad), "GPU rejects n_random = 0",
          "expect invalid_argument");
    bad = kpm::KpmParams{};
    bad.a = 4.0;
    check(throws_invalid(bad), "GPU rejects a <= spectral bound 4",
          "expect invalid_argument");
    // With a shift b, containment of H' = (H-bI)/a in [-1,1] needs
    // a > 4 + |b|: spec(H-bI) reaches -4-b. a = 4.5, b = 1 must throw.
    bad = kpm::KpmParams{};
    bad.a = 4.5;
    bad.b = 1.0;
    check(throws_invalid(bad), "GPU rejects a <= 4 + |b|",
          "a=4.5, b=1.0: expect invalid_argument");

    const auto empty_throws = [](bool fp32) {
      const kpm::CsrMatrix empty;
      const kpm::KpmParams q;
      try {
        if (fp32)
          kpm::chebyshev_moments_gpu_fp32(empty, q, kpm::GpuKernelMode::Fused);
        else
          kpm::chebyshev_moments_gpu(empty, q, kpm::GpuKernelMode::Fused);
      } catch (const std::invalid_argument&) {
        return true;
      } catch (const std::exception&) {
      }
      return false;
    };
    check(empty_throws(false), "GPU FP64 rejects an empty KPM matrix",
          "hand-built CsrMatrix with n=0: expect invalid_argument");
    check(empty_throws(true), "GPU FP32 rejects an empty KPM matrix",
          "hand-built CsrMatrix with n=0: expect invalid_argument");

    // n_reps = 0 must throw before touching the device: unchecked, the
    // reps vector stays empty and the median/min/max reads dereference it
    // (SIGSEGV on the unguarded code).
    const auto throws_on_zero_reps = [&H](int which) {
      const kpm::KpmParams q;
      try {
        if (which == 0)
          kpm::bench_moment_loop_fp64(H, q, kpm::GpuKernelMode::Fused, 0);
        else if (which == 1)
          kpm::bench_moment_loop_fp32(H, q, kpm::GpuKernelMode::Fused, 0);
        else
          kpm::bench_triad_fp64(0);
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    check(throws_on_zero_reps(0), "bench fp64 rejects n_reps = 0",
          "expect invalid_argument");
    check(throws_on_zero_reps(1), "bench fp32 rejects n_reps = 0",
          "expect invalid_argument");
    check(throws_on_zero_reps(2), "triad bench rejects n_reps = 0",
          "expect invalid_argument");

    // A shifted run on the GPU must match the CPU path; b is otherwise
    // exercised nowhere (b = 0 in every other gate).
    kpm::KpmParams shifted;
    shifted.a = 5.5;
    shifted.b = 1.0;
    const auto mu_cpu_b = kpm::chebyshev_moments(H, shifted);
    const auto r_gpu_b =
        kpm::chebyshev_moments_gpu(H, shifted, kpm::GpuKernelMode::FusedDot);
    const double d_b = linf_diff(r_gpu_b.moments, mu_cpu_b);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu - mu_cpu| = %.3e (b=1)", d_b);
    check(d_b < 1e-12, "FP64 GPU moments match CPU on a shifted run (b=1)",
          buf);

    const auto mu_cpu = kpm::chebyshev_moments(H, p);

    const auto r64n = kpm::chebyshev_moments_gpu(H, p, kpm::GpuKernelMode::Naive);
    const auto r64f = kpm::chebyshev_moments_gpu(H, p, kpm::GpuKernelMode::Fused);

    const double d64n = linf_diff(r64n.moments, mu_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_naive - mu_cpu| = %.3e", d64n);
    check(d64n < 1e-12, "R3 FP64 naive GPU moments match CPU (L=14)", buf);

    const double d64f = linf_diff(r64f.moments, mu_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused - mu_cpu| = %.3e", d64f);
    check(d64f < 1e-12, "R4 FP64 fused GPU moments match CPU (L=14)", buf);

    const auto r64fd =
        kpm::chebyshev_moments_gpu(H, p, kpm::GpuKernelMode::FusedDot);
    const double d64fd = linf_diff(r64fd.moments, mu_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused_dot - mu_cpu| = %.3e",
                  d64fd);
    check(d64fd < 1e-12, "Fused-dot FP64 GPU moments match CPU (L=14)", buf);

    const auto r32n =
        kpm::chebyshev_moments_gpu_fp32(H, p, kpm::GpuKernelMode::Naive);
    const auto r32f =
        kpm::chebyshev_moments_gpu_fp32(H, p, kpm::GpuKernelMode::Fused);
    const double d32n = linf_diff(r32n.moments, mu_cpu);
    const double d32f = linf_diff(r32f.moments, mu_cpu);
    std::snprintf(buf, sizeof buf,
                  "linf |mu_fp32 - mu_cpu|: naive %.3e, fused %.3e (loose "
                  "stochastic bound; FP64 is the physics default)",
                  d32n, d32f);
    check(d32n < 1e-3 && d32f < 1e-3,
          "R3/R4 FP32 moments within FP32 noise of CPU FP64", buf);

    // ---------- L=8 edge case: n = 64 < one 256-thread block ----------
    const kpm::CsrMatrix H8 = kpm::square_lattice(8);
    const auto mu8_cpu = kpm::chebyshev_moments(H8, p);
    const auto r8f = kpm::chebyshev_moments_gpu(H8, p, kpm::GpuKernelMode::Fused);
    const double d8 = linf_diff(r8f.moments, mu8_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused - mu_cpu| = %.3e", d8);
    check(d8 < 1e-12, "R4 FP64 fused GPU moments match CPU (L=8, n < block)",
          buf);
    const auto r8fd =
        kpm::chebyshev_moments_gpu(H8, p, kpm::GpuKernelMode::FusedDot);
    const double d8fd = linf_diff(r8fd.moments, mu8_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused_dot - mu_cpu| = %.3e",
                  d8fd);
    check(d8fd < 1e-12,
          "Fused-dot FP64 GPU moments match CPU (L=8, n < block)", buf);

    // ---------- L=17: n = 289 > kBlock, first multi-block grid ----------
    // Exercises the cross-block atomicAdd in the <r|t> reduction, which the
    // L=14/L=8 single-block runs never touch.
    const kpm::CsrMatrix H17 = kpm::square_lattice(17);
    const auto mu17_cpu = kpm::chebyshev_moments(H17, p);
    const auto r17n = kpm::chebyshev_moments_gpu(H17, p, kpm::GpuKernelMode::Naive);
    const auto r17f = kpm::chebyshev_moments_gpu(H17, p, kpm::GpuKernelMode::Fused);

    const double d17n = linf_diff(r17n.moments, mu17_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_naive - mu_cpu| = %.3e", d17n);
    check(d17n < 1e-13, "R3 FP64 naive GPU moments match CPU (L=17, multi-block)",
          buf);

    const double d17f = linf_diff(r17f.moments, mu17_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused - mu_cpu| = %.3e", d17f);
    check(d17f < 1e-13, "R4 FP64 fused GPU moments match CPU (L=17, multi-block)",
          buf);

    // Naive and fused apply identical per-row arithmetic; only the cross-block
    // atomicAdd arrival order in the dot can differ.
    const double d17nf = linf_diff(r17n.moments, r17f.moments);
    std::snprintf(buf, sizeof buf, "linf |mu_naive - mu_fused| = %.3e", d17nf);
    check(d17nf < 1e-14, "R3/R4 GPU moments agree (L=17, multi-block)", buf);

    // FusedDot folds the dot into the fused kernel with the same reduction tree
    // over the same per-element products.
    const auto r17fd =
        kpm::chebyshev_moments_gpu(H17, p, kpm::GpuKernelMode::FusedDot);
    const double d17fd = linf_diff(r17fd.moments, mu17_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused_dot - mu_cpu| = %.3e",
                  d17fd);
    check(d17fd < 1e-13,
          "Fused-dot FP64 GPU moments match CPU (L=17, multi-block)", buf);
    const double d17ffd = linf_diff(r17f.moments, r17fd.moments);
    std::snprintf(buf, sizeof buf, "linf |mu_fused - mu_fused_dot| = %.3e",
                  d17ffd);
    check(d17ffd < 1e-14, "R4 fused vs fused-dot GPU moments agree (L=17, multi-block)", buf);

    // ---------- large sizes: benchmark-class grids, reduced moment work ----------
    // CPU oracle stays cheap at these n_cheb/R; the point is the grid path,
    // not statistics. Looser bound than L<=17: the reduction sums more terms
    // (observed ~1e-14 at L=128, ~7e-14 at L=256).
    kpm::KpmParams p128;
    p128.n_cheb = 256;
    p128.n_random = 4;
    const kpm::CsrMatrix H128 = kpm::square_lattice(128);
    const auto mu128_cpu = kpm::chebyshev_moments(H128, p128);
    const auto r128n =
        kpm::chebyshev_moments_gpu(H128, p128, kpm::GpuKernelMode::Naive);
    const auto r128f =
        kpm::chebyshev_moments_gpu(H128, p128, kpm::GpuKernelMode::Fused);
    const double d128n = linf_diff(r128n.moments, mu128_cpu);
    const double d128f = linf_diff(r128f.moments, mu128_cpu);
    const auto r128fd =
        kpm::chebyshev_moments_gpu(H128, p128, kpm::GpuKernelMode::FusedDot);
    const double d128fd = linf_diff(r128fd.moments, mu128_cpu);
    std::snprintf(buf, sizeof buf,
                  "linf |mu_gpu - mu_cpu|: naive %.3e, fused %.3e", d128n,
                  d128f);
    check(d128n < 1e-12 && d128f < 1e-12,
          "FP64 GPU moments match CPU (L=128, 64 blocks)", buf);
    std::snprintf(buf, sizeof buf,
                  "linf |mu_gpu_fused_dot - mu_cpu| = %.3e", d128fd);
    check(d128fd < 1e-12,
          "Fused-dot FP64 GPU moments match CPU (L=128, 64 blocks)", buf);

    kpm::KpmParams p256;
    p256.n_cheb = 64;
    p256.n_random = 2;
    const kpm::CsrMatrix H256 = kpm::square_lattice(256);
    const auto mu256_cpu = kpm::chebyshev_moments(H256, p256);
    const auto r256f =
        kpm::chebyshev_moments_gpu(H256, p256, kpm::GpuKernelMode::Fused);
    const double d256f = linf_diff(r256f.moments, mu256_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused - mu_cpu| = %.3e",
                  d256f);
    check(d256f < 1e-12, "FP64 fused GPU moments match CPU (L=256, 256 blocks)",
          buf);
    const auto r256fd =
        kpm::chebyshev_moments_gpu(H256, p256, kpm::GpuKernelMode::FusedDot);
    const double d256fd = linf_diff(r256fd.moments, mu256_cpu);
    std::snprintf(buf, sizeof buf, "linf |mu_gpu_fused_dot - mu_cpu| = %.3e",
                  d256fd);
    check(d256fd < 1e-12,
          "Fused-dot FP64 GPU moments match CPU (L=256, 256 blocks)", buf);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_gpu_kpm failed: %s\n", e.what());
    return 1;
  }

  std::printf("%s (%d failure%s)\n",
              failures == 0 ? "ALL CHECKS PASSED" : "FAILURES", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}
