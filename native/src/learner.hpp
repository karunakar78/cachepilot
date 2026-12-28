// Online learning with delayed labels (mirrors cachepilot.ml.learner.OnlineLearner).
//
// A request's label ("is this key requested again within `horizon` requests?") is only known
// `horizon` requests later, so each feature row is held back until its label has matured. Only
// matured rows reach the training buffer.
#pragma once

#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "scorer.hpp"

namespace cachepilot {

// rows: n x n_features, row-major. Returns the fitted scorer.
using Trainer = std::function<LinearScorer(const std::vector<double>& rows,
                                           const std::vector<int64_t>& labels, std::size_t n,
                                           std::size_t n_features)>;

struct Record {
  int64_t t;
  std::string key;
  std::vector<double> row;  // the caller may patch size and cost in place before it matures
  int label = 0;
};

class OnlineLearner {
 public:
  OnlineLearner(int64_t horizon, std::size_t n_features, int64_t window, int64_t retrain_every,
                int64_t min_samples, Trainer trainer)
      : horizon_(horizon),
        n_features_(n_features),
        window_(static_cast<std::size_t>(window)),
        retrain_every_(retrain_every),
        min_samples_(min_samples),
        trainer_(std::move(trainer)) {}

  // Register request t. Returns the stored record so the caller can patch its row.
  // Call exactly once per request, in order.
  Record* observe(int64_t t, const std::string& key, std::vector<double> row) {
    while (!pending_.empty() && pending_.front().t + horizon_ < t) {  // label window has passed
      Record& rec = pending_.front();
      auto it = open_.find(rec.key);
      if (it != open_.end() && it->second == &rec) open_.erase(it);
      buffer_.push_back(std::move(rec));
      if (buffer_.size() > window_) buffer_.pop_front();
      pending_.pop_front();
    }
    auto prev = open_.find(key);
    if (prev != open_.end()) prev->second->label = 1;  // older records matured above
    pending_.push_back(Record{t, key, std::move(row), 0});
    Record* record = &pending_.back();
    open_[key] = record;
    return record;
  }

  bool maybe_retrain(int64_t t) {
    if (static_cast<int64_t>(buffer_.size()) < min_samples_) return false;
    if (last_train_ && t - *last_train_ < retrain_every_) return false;
    last_train_ = t;
    std::size_t positives = 0;
    for (const Record& r : buffer_) positives += static_cast<std::size_t>(r.label);
    if (positives == 0 || positives == buffer_.size()) return false;  // a single class
    const std::size_t n = buffer_.size();
    std::vector<double> rows;
    rows.reserve(n * n_features_);
    std::vector<int64_t> labels;
    labels.reserve(n);
    for (const Record& r : buffer_) {
      rows.insert(rows.end(), r.row.begin(), r.row.end());
      labels.push_back(r.label);
    }
    const auto start = std::chrono::steady_clock::now();
    scorer_ = trainer_(rows, labels, n, n_features_);
    train_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    ++retrains_;
    return true;
  }

  void set_scorer(LinearScorer scorer) { scorer_ = std::move(scorer); }
  const LinearScorer* scorer() const { return scorer_ ? &*scorer_ : nullptr; }
  int64_t horizon() const { return horizon_; }
  std::size_t buffered() const { return buffer_.size(); }
  int64_t retrains() const { return retrains_; }
  double train_seconds() const { return train_seconds_; }

 private:
  int64_t horizon_;
  std::size_t n_features_;
  std::size_t window_;
  int64_t retrain_every_;
  int64_t min_samples_;
  Trainer trainer_;
  std::deque<Record> pending_;  // oldest first, labels not yet final
  std::unordered_map<std::string, Record*> open_;  // newest unresolved record per key
  std::deque<Record> buffer_;                      // matured rows, at most `window`
  std::optional<int64_t> last_train_;
  std::optional<LinearScorer> scorer_;
  int64_t retrains_ = 0;
  double train_seconds_ = 0.0;
};

}  // namespace cachepilot
