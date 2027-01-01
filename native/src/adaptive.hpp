// Adaptive cache core (mirrors cachepilot.policies.adaptive.AdaptiveCache).
//
// An LRU cache whose admission and (optionally) eviction decisions use a reuse model that is
// retrained online, guarded by a shadow LRU that triggers a fallback to plain LRU when the model
// does clearly worse. Generic over the stored value type, so it does not depend on Python.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "learner.hpp"
#include "lru.hpp"
#include "scorer.hpp"
#include "tracker.hpp"

namespace cachepilot {

struct CacheCounters {
  int64_t hits = 0, misses = 0, admissions = 0, rejections = 0, evictions = 0;
};

struct AdaptiveParams {
  int64_t capacity = 1;
  int64_t horizon = 1, window = 20000, retrain_every = 10000, min_samples = 2000;
  bool admission = true;
  double admit_margin = 1.0;
  std::vector<double> admit_arms;  // two or more: choose the margin among these while running
  int64_t eviction_sample = 1;
  bool guard = true;
  int64_t guard_window = 5000;
  double guard_margin = 0.02;
  int64_t guard_cooldown = 2;
};

// Automatic admission margin (keep in sync with cachepilot.policies.adaptive).
constexpr double kArmAlpha = 0.3;
constexpr int64_t kArmGapEarly = 6, kArmGapLate = 24, kArmEarlyWindows = 60;

template <class V>
class AdaptiveCore {
 public:
  AdaptiveCore(AdaptiveParams p, FeatureConfig features, int64_t max_tracked_keys, Trainer trainer)
      : p_(p),
        n_features_(features.n_features()),
        tracker_(std::move(features), max_tracked_keys),
        learner_(p.horizon, n_features_, p.window, p.retrain_every, p.min_samples,
                 std::move(trainer)),
        scratch_(n_features_),
        peek_row_(n_features_) {
    if (p_.guard) shadow_.emplace(p_.capacity);
    margin_ = p_.admit_margin;
    if (!p_.admit_arms.empty()) {
      arm_value_.assign(p_.admit_arms.size(), 0.0);
      arm_seen_.assign(p_.admit_arms.size(), false);
      margin_ = p_.admit_arms[0];
    }
  }

  // ---- public API ----------------------------------------------------------

  // Returns the stored value, or nullptr on a miss.
  const V* get(const std::string& key) {
    auto* node = cache_.find(key);
    double size = 1, cost = 1.0;
    if (node != nullptr) {
      size = static_cast<double>(node->value.weight);
      cost = node->value.cost;
    }
    const int64_t t = tracker_.t();
    std::vector<double> row(n_features_);
    tracker_.observe(key, size, cost, row.data());
    current_ = learner_.observe(t, key, std::move(row));
    learner_.maybe_retrain(t);
    if (shadow_) {
      const bool shadow_hit = shadow_->get(key);
      if (shadow_hit) {
        shadow_miss_.reset();
      } else {
        shadow_miss_ = key;
      }
      guard_tick(node != nullptr, shadow_hit);
    }
    if (node == nullptr) {
      ++stats_.misses;
      return nullptr;
    }
    ++stats_.hits;
    cache_.touch(node);
    return &node->value.value;
  }

  bool set(const std::string& key, V value, int64_t weight, double cost) {
    if (current_ != nullptr && current_->key == key) {
      current_->row[0] = static_cast<double>(weight);  // the request's size and cost are now known
      current_->row[1] = cost;
      cand_row_ = current_->row.data();
      current_ = nullptr;
    } else {
      tracker_.peek(key, static_cast<double>(weight), cost, peek_row_.data());
      cand_row_ = peek_row_.data();
    }
    cand_cost_ = cost;
    if (shadow_ && shadow_miss_ && *shadow_miss_ == key) {
      shadow_->set(key, weight);
      shadow_miss_.reset();
    }
    const bool admitted = base_set(key, std::move(value), weight, cost);
    cand_row_ = nullptr;
    planned_.reset();
    return admitted;
  }

  bool erase(const std::string& key) {
    if (shadow_) shadow_->erase(key);
    if (cache_.find(key) == nullptr) return false;
    remove(key);
    return true;
  }

  void clear() {
    if (shadow_) shadow_->clear();
    cache_.clear();
    weight_ = 0;
  }

  bool contains(const std::string& key) const { return cache_.find(key) != nullptr; }
  std::size_t size() const { return cache_.size(); }
  int64_t capacity() const { return p_.capacity; }
  int64_t current_weight() const { return weight_; }
  const CacheCounters& stats() const { return stats_; }
  void reset_stats() { stats_ = CacheCounters{}; }

  void set_scorer(LinearScorer scorer) { learner_.set_scorer(std::move(scorer)); }

  // The feature row `key` would get if requested next (for tests and debugging).
  std::vector<double> peek_features(const std::string& key, double size, double cost) const {
    std::vector<double> row(n_features_);
    tracker_.peek(key, size, cost, row.data());
    return row;
  }

  struct Introspection {
    const char* mode;
    int64_t retrains;
    double train_seconds;
    std::size_t training_rows;
    int64_t fallbacks;
    std::size_t tracked_keys;
    int64_t requests;
    double admit_margin;
  };
  Introspection introspect() const {
    const char* mode = learner_.scorer() == nullptr ? "warmup" : (fallback_ ? "fallback" : "model");
    return {mode,      learner_.retrains(), learner_.train_seconds(), learner_.buffered(),
            fallbacks_, tracker_.tracked_keys(), tracker_.t(), margin_};
  }

 private:
  struct Entry {
    V value;
    int64_t weight;
    double cost;
  };

  bool model_active() const { return !fallback_ && learner_.scorer() != nullptr; }

  void remove(const std::string& key) {
    weight_ -= cache_.find(key)->value.weight;
    cache_.erase(key);
  }

  bool base_set(const std::string& key, V value, int64_t weight, double cost) {
    if (cache_.find(key) != nullptr) remove(key);
    if (weight > p_.capacity || !admit(weight)) {
      ++stats_.rejections;
      return false;
    }
    while (weight_ + weight > p_.capacity) {
      const std::string victim = choose_victim();
      remove(victim);
      ++stats_.evictions;
    }
    cache_.insert(key, Entry{std::move(value), weight, cost});
    weight_ += weight;
    ++stats_.admissions;
    return true;
  }

  // Admit a missed object only if it looks at least as valuable as the entry it displaces.
  bool admit(int64_t weight) {
    if (!p_.admission || !model_active()) return true;
    if (weight_ + weight <= p_.capacity) return true;  // nothing has to be displaced
    std::string victim = pick_victim();
    const double new_value =
        learner_.scorer()->predict_proba(cand_row_) * cand_cost_ / static_cast<double>(weight);
    const bool ok = new_value >= margin_ * value(victim);
    planned_ = std::move(victim);
    return ok;
  }

  std::string choose_victim() {
    if (planned_) {
      std::string victim = std::move(*planned_);
      planned_.reset();
      if (cache_.find(victim) != nullptr) return victim;
    }
    return pick_victim();
  }

  // Expected benefit per unit of space of keeping `key`: p(reuse) x cost / size.
  double value(const std::string& key) {
    const auto* node = cache_.find(key);
    tracker_.peek(key, static_cast<double>(node->value.weight), node->value.cost, scratch_.data());
    return learner_.scorer()->predict_proba(scratch_.data()) * node->value.cost /
           static_cast<double>(node->value.weight);
  }

  std::string pick_victim() {
    if (p_.eviction_sample == 1 || !model_active()) return cache_.oldest();
    const std::string* best = nullptr;
    double best_value = 0.0;
    int64_t seen = 0;
    for (const std::string* key : cache_.order()) {
      if (seen++ == p_.eviction_sample) break;
      const double v = value(*key);
      if (best == nullptr || v < best_value) {  // ties keep the older entry
        best = key;
        best_value = v;
      }
    }
    return *best;
  }

  void guard_tick(bool hit, bool shadow_hit) {
    ++g_n_;
    g_hits_ += hit ? 1 : 0;
    g_shadow_ += shadow_hit ? 1 : 0;
    if (g_n_ < p_.guard_window) return;
    if (!p_.admit_arms.empty() && !fallback_ && learner_.scorer() != nullptr) {
      select_margin(static_cast<double>(g_hits_ - g_shadow_) / static_cast<double>(g_n_));
    }
    if (!fallback_) {
      const double behind =
          static_cast<double>(g_shadow_) - p_.guard_margin * static_cast<double>(g_n_);
      if (learner_.scorer() != nullptr && static_cast<double>(g_hits_) < behind) {
        ++streak_;
        fallback_ = true;
        // back off: each consecutive failed trial doubles the wait (capped at 32x)
        cooldown_ = p_.guard_cooldown * (int64_t{1} << std::min<int64_t>(streak_ - 1, 5));
        ++fallbacks_;
      } else if (learner_.scorer() != nullptr) {
        streak_ = 0;
      }
    } else {
      if (--cooldown_ <= 0) fallback_ = false;
    }
    g_n_ = g_hits_ = g_shadow_ = 0;
  }

  // Score the margin that just ran (hit-ratio lead over the shadow LRU) and pick the next:
  // every margin once in order, then the best, with a trial of another every few windows.
  void select_margin(double advantage) {
    const std::size_t n = arm_value_.size();
    if (!arm_seen_[arm_]) {
      arm_value_[arm_] = advantage;
      arm_seen_[arm_] = true;
    } else {
      arm_value_[arm_] = arm_value_[arm_] + kArmAlpha * (advantage - arm_value_[arm_]);
    }
    ++arm_windows_;
    std::size_t next = n;
    for (std::size_t i = 0; i < n; ++i) {
      if (!arm_seen_[i]) {
        next = i;
        break;
      }
    }
    if (next == n) {
      std::size_t best = 0;
      for (std::size_t i = 1; i < n; ++i) {
        if (arm_value_[i] > arm_value_[best]) best = i;  // first one on ties
      }
      const int64_t gap = arm_windows_ < kArmEarlyWindows ? kArmGapEarly : kArmGapLate;
      if (arm_windows_ % gap == 0) {
        const std::size_t k = static_cast<std::size_t>(probe_++) % (n - 1);
        next = k < best ? k : k + 1;  // the k-th arm other than `best`
      } else {
        next = best;
      }
    }
    arm_ = next;
    margin_ = p_.admit_arms[next];
  }

  AdaptiveParams p_;
  std::size_t n_features_;
  FeatureTracker tracker_;
  OnlineLearner learner_;
  LruMap<Entry> cache_;
  int64_t weight_ = 0;
  CacheCounters stats_;

  // the request being processed: set by get(), consumed by set()
  Record* current_ = nullptr;
  const double* cand_row_ = nullptr;
  double cand_cost_ = 0.0;
  std::optional<std::string> planned_;
  std::vector<double> scratch_, peek_row_;

  // shadow LRU and fallback guard
  std::optional<WeightedLru> shadow_;
  std::optional<std::string> shadow_miss_;
  bool fallback_ = false;
  int64_t cooldown_ = 0, streak_ = 0, fallbacks_ = 0;
  int64_t g_n_ = 0, g_hits_ = 0, g_shadow_ = 0;

  // automatic admission margin
  double margin_ = 1.0;
  std::size_t arm_ = 0;
  std::vector<double> arm_value_;
  std::vector<bool> arm_seen_;
  int64_t arm_windows_ = 0, probe_ = 0;
};

}  // namespace cachepilot
