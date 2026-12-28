// Incremental feature extraction (mirrors cachepilot.ml.features.FeatureTracker).
//
// The feature row for a request uses only earlier requests plus the request's own size and
// cost. Arithmetic is kept in exactly the same order as the Python code, so the two
// implementations produce bit-identical rows.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "lru.hpp"

namespace cachepilot {

struct FeatureConfig {
  std::vector<int64_t> windows;
  int64_t phase_window = 1000;

  int64_t cap() const { return windows.back(); }
  std::size_t n_features() const { return 9 + windows.size() + 2; }
};

class FeatureTracker {
 public:
  // max_keys == 0 keeps every key.
  FeatureTracker(FeatureConfig config, int64_t max_keys)
      : config_(std::move(config)), max_keys_(max_keys) {
    if (config_.windows.empty()) throw std::invalid_argument("windows must not be empty");
  }

  int64_t t() const { return t_; }
  std::size_t tracked_keys() const { return states_.size(); }
  const FeatureConfig& config() const { return config_; }

  // The row the key would have if it were requested next. No state changes.
  void peek(const std::string& key, double size, double cost, double* out) const {
    const auto* node = states_.find(key);
    write_row(node ? &node->value : nullptr, t_, size, cost, out);
  }

  // The row for the request arriving now (history only); then records the request.
  void observe(const std::string& key, double size, double cost, double* out) {
    auto* node = states_.find(key);
    write_row(node ? &node->value : nullptr, t_, size, cost, out);
    update(key, node, t_);
    ++t_;
  }

 private:
  struct KeyState {
    int64_t first, last, count = 1;
    std::vector<int64_t> recent;  // access indices within the largest window, ascending
    int64_t gap_n = 0;            // inter-arrival gaps seen (Welford running mean / variance)
    double gap_mean = 0.0, gap_m2 = 0.0;
    explicit KeyState(int64_t t) : first(t), last(t), recent{t} {}
  };
  using Node = LruMap<KeyState>::Node;

  void write_row(const KeyState* st, int64_t t, double size, double cost, double* out) const {
    const double cap = static_cast<double>(config_.cap());
    out[0] = size;
    out[1] = cost;
    std::size_t i = 9;
    if (st == nullptr) {
      out[2] = 1;
      out[3] = 0;
      out[4] = cap;
      out[5] = 0;
      out[6] = cap;
      out[7] = 0.0;
      out[8] = 1.0;
      for (std::size_t w = 0; w < config_.windows.size(); ++w) out[i++] = 0;
    } else {
      const int64_t since_last = std::min<int64_t>(t - st->last, config_.cap());
      double iat_mean, iat_std;
      if (st->gap_n == 0) {  // only one past access, so no gap yet
        iat_mean = cap;
        iat_std = 0.0;
      } else {
        iat_mean = std::min(st->gap_mean, cap);
        iat_std = std::sqrt(st->gap_m2 / static_cast<double>(st->gap_n));
      }
      out[2] = 0;
      out[3] = static_cast<double>(st->count);
      out[4] = static_cast<double>(since_last);
      out[5] = static_cast<double>(t - st->first);
      out[6] = iat_mean;
      out[7] = iat_std;
      out[8] = static_cast<double>(since_last) / iat_mean;
      const auto& recent = st->recent;
      for (int64_t w : config_.windows) {
        auto first = std::lower_bound(recent.begin(), recent.end(), t - w);
        out[i++] = static_cast<double>(recent.end() - first);
      }
    }
    if (!recent_.empty()) {
      out[i++] = static_cast<double>(recent_counts_.size()) / static_cast<double>(recent_.size());
      out[i++] = static_cast<double>(recent_new_) / static_cast<double>(recent_.size());
    } else {
      out[i++] = 1.0;  // nothing seen yet: treat as all-new
      out[i++] = 1.0;
    }
  }

  void update(const std::string& key, Node* node, int64_t t) {
    const bool is_new = node == nullptr;
    if (is_new) {
      states_.insert(key, KeyState(t));
      if (max_keys_ > 0 && static_cast<int64_t>(states_.size()) > max_keys_) states_.pop_oldest();
    } else {
      KeyState& st = node->value;
      const int64_t gap = t - st.last;
      st.gap_n += 1;
      const double delta = static_cast<double>(gap) - st.gap_mean;
      st.gap_mean += delta / static_cast<double>(st.gap_n);
      st.gap_m2 += delta * (static_cast<double>(gap) - st.gap_mean);
      st.last = t;
      st.count += 1;
      auto stale = std::lower_bound(st.recent.begin(), st.recent.end(), t - config_.cap());
      st.recent.erase(st.recent.begin(), stale);
      st.recent.push_back(t);
      states_.touch(node);
    }
    recent_.emplace_back(key, is_new);
    ++recent_counts_[key];
    recent_new_ += is_new ? 1 : 0;
    if (static_cast<int64_t>(recent_.size()) > config_.phase_window) {
      auto [old_key, old_new] = std::move(recent_.front());
      recent_.pop_front();
      auto it = recent_counts_.find(old_key);
      if (--it->second == 0) recent_counts_.erase(it);
      recent_new_ -= old_new ? 1 : 0;
    }
  }

  FeatureConfig config_;
  int64_t max_keys_;
  int64_t t_ = 0;
  LruMap<KeyState> states_;
  std::deque<std::pair<std::string, bool>> recent_;  // last phase_window (key, was_first_ever)
  std::unordered_map<std::string, int64_t> recent_counts_;
  int64_t recent_new_ = 0;
};

}  // namespace cachepilot
