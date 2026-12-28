// Logistic regression folded into one multiply-add per feature (mirrors cachepilot.ml.scorer).
#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

namespace cachepilot {

struct LinearScorer {
  std::vector<double> weights;
  double bias = 0.0;
  std::vector<uint8_t> log_mask;

  double predict_proba(const double* row) const {
    double z = bias;
    for (std::size_t i = 0; i < weights.size(); ++i) {
      z += weights[i] * (log_mask[i] ? std::log1p(row[i]) : row[i]);
    }
    if (z >= 0) return 1.0 / (1.0 + std::exp(-z));
    const double e = std::exp(z);
    return e / (1.0 + e);
  }
};

}  // namespace cachepilot
