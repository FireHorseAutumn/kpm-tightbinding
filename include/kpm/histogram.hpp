#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kpm {

/// Normalized DOS histogram on bins of width dE centered at
/// -4, -4+dE, ..., 4. rho = count / (N * dE), so the histogram
/// integrates to 1. Throws if a sample falls outside [-4-dE/2, 4+dE/2],
/// if dE is not positive and finite, if the bin count would overflow
/// int, or if evals is empty (the N in the normalization).
inline std::vector<std::pair<double, double>>
dos_histogram(const std::vector<double>& evals, double dE) {
  // Unguarded, dE = 0 made 8/dE inf and the llround bin count UB; empty
  // evals normalized every bin to NaN.
  if (!std::isfinite(dE) || dE <= 0.0)
    throw std::invalid_argument(
        "dos_histogram: dE must be positive and finite");
  if (8.0 / dE >= static_cast<double>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("dos_histogram: bin count overflows int");
  if (evals.empty())
    throw std::invalid_argument("dos_histogram: no eigenvalues");
  const int n_bins = static_cast<int>(std::llround(8.0 / dE)) + 1;
  std::vector<std::pair<double, double>> hist(n_bins);
  for (int k = 0; k < n_bins; ++k) {
    hist[k].first = -4.0 + k * dE;
    hist[k].second = 0.0;
  }
  for (double E : evals) {
    const int k = static_cast<int>(std::floor((E + 4.0 + 0.5 * dE) / dE));
    if (k < 0 || k >= n_bins)
      throw std::out_of_range("dos_histogram: eigenvalue outside [-4, 4]");
    hist[k].second += 1.0;
  }
  for (auto& bin : hist)
    bin.second /= static_cast<double>(evals.size()) * dE;
  return hist;
}

} // namespace kpm
