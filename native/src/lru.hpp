// Recency-ordered, string-keyed containers. Oldest entry first; every operation is O(1).
#pragma once

#include <cstdint>
#include <iterator>
#include <list>
#include <string>
#include <unordered_map>
#include <utility>

namespace cachepilot {

template <class V>
class LruMap {
 public:
  struct Node {
    V value;
    std::list<const std::string*>::iterator pos;
  };

  Node* find(const std::string& key) {
    auto it = map_.find(key);
    return it == map_.end() ? nullptr : &it->second;
  }
  const Node* find(const std::string& key) const {
    auto it = map_.find(key);
    return it == map_.end() ? nullptr : &it->second;
  }

  // The key must be absent. The new entry becomes the most recent one.
  V& insert(const std::string& key, V value) {
    auto it = map_.emplace(key, Node{std::move(value), {}}).first;
    order_.push_back(&it->first);
    it->second.pos = std::prev(order_.end());
    return it->second.value;
  }

  void touch(Node* node) { order_.splice(order_.end(), order_, node->pos); }

  bool erase(const std::string& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return false;
    order_.erase(it->second.pos);
    map_.erase(it);
    return true;
  }

  void pop_oldest() {
    const std::string key = *order_.front();  // copy: erase() invalidates the pointer
    erase(key);
  }

  const std::string& oldest() const { return *order_.front(); }
  const std::list<const std::string*>& order() const { return order_; }
  std::size_t size() const { return map_.size(); }
  bool empty() const { return map_.empty(); }

  void clear() {
    map_.clear();
    order_.clear();
  }

 private:
  std::unordered_map<std::string, Node> map_;
  std::list<const std::string*> order_;  // points at the keys stored inside map_ nodes
};

// Keys and weights only: the policy-free LRU used as the "shadow" baseline.
class WeightedLru {
 public:
  explicit WeightedLru(int64_t capacity) : capacity_(capacity) {}

  bool get(const std::string& key) {
    auto* node = map_.find(key);
    if (node == nullptr) return false;
    map_.touch(node);
    return true;
  }

  void set(const std::string& key, int64_t weight) {
    erase(key);
    if (weight > capacity_) return;
    while (weight_ + weight > capacity_) {
      weight_ -= map_.find(map_.oldest())->value;
      map_.pop_oldest();
    }
    map_.insert(key, weight);
    weight_ += weight;
  }

  void erase(const std::string& key) {
    if (auto* node = map_.find(key)) {
      weight_ -= node->value;
      map_.erase(key);
    }
  }

  void clear() {
    map_.clear();
    weight_ = 0;
  }

  bool contains(const std::string& key) const { return map_.find(key) != nullptr; }
  std::size_t size() const { return map_.size(); }

 private:
  int64_t capacity_;
  int64_t weight_ = 0;
  LruMap<int64_t> map_;
};

}  // namespace cachepilot
