// Python bindings: cachepilot_native._core.NativeAdaptiveCache.
//
// Keys must be str. Values are arbitrary Python objects. The class is not thread-safe, like the
// pure-Python caches. Training stays in Python: when a retrain is due the matured rows are handed
// to the trainer callable as numpy arrays, and the scorer it returns (weights, bias, log_mask) is
// copied into the C++ scorer.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "adaptive.hpp"

namespace py = pybind11;
using namespace cachepilot;

namespace {

std::string key_string(const py::handle& key) {
  if (!PyUnicode_Check(key.ptr())) throw py::type_error("native cache keys must be str");
  Py_ssize_t n = 0;
  const char* data = PyUnicode_AsUTF8AndSize(key.ptr(), &n);
  if (data == nullptr) throw py::error_already_set();
  return std::string(data, static_cast<std::size_t>(n));
}

int64_t positive_weight(const py::object& weight) {
  if (!PyLong_Check(weight.ptr()) || PyBool_Check(weight.ptr())) {
    throw py::value_error("weight must be a positive integer, got " + std::string(py::repr(weight)));
  }
  const long long w = PyLong_AsLongLong(weight.ptr());
  if (w == -1 && PyErr_Occurred()) throw py::error_already_set();
  if (w <= 0) {
    throw py::value_error("weight must be a positive integer, got " + std::string(py::repr(weight)));
  }
  return static_cast<int64_t>(w);
}

double cost_of(const py::object& metadata) {
  if (metadata.is_none()) return 1.0;
  return py::float_(metadata.attr("get")("cost", 1.0)).cast<double>();
}

LinearScorer scorer_from(const std::vector<double>& weights, double bias,
                         const std::vector<bool>& log_mask, std::size_t n_features) {
  if (weights.size() != n_features || log_mask.size() != n_features) {
    throw py::value_error("scorer has " + std::to_string(weights.size()) + " weights but " +
                          std::to_string(n_features) + " features are tracked");
  }
  LinearScorer s;
  s.weights = weights;
  s.bias = bias;
  s.log_mask.assign(log_mask.begin(), log_mask.end());
  return s;
}

// Wraps a Python trainer: (rows: ndarray[n, f], labels: ndarray[n]) -> object with
// .weights, .bias, .log_mask (e.g. cachepilot.ml.scorer.LinearScorer).
Trainer wrap_trainer(py::object fn) {
  return [fn = std::move(fn)](const std::vector<double>& rows, const std::vector<int64_t>& labels,
                              std::size_t n, std::size_t f) {
    py::array_t<double> x({n, f});
    std::memcpy(x.mutable_data(), rows.data(), rows.size() * sizeof(double));
    py::array_t<int64_t> y(n);
    std::memcpy(y.mutable_data(), labels.data(), labels.size() * sizeof(int64_t));
    py::object result = fn(x, y);
    return scorer_from(result.attr("weights").cast<std::vector<double>>(),
                       result.attr("bias").cast<double>(),
                       result.attr("log_mask").cast<std::vector<bool>>(), f);
  };
}

using Core = AdaptiveCore<py::object>;

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "C++ implementation of the adaptive cache hot path.";

  py::class_<Core>(m, "NativeAdaptiveCache")
      .def(py::init([](int64_t capacity, std::vector<int64_t> windows, int64_t phase_window,
                       int64_t horizon, int64_t window, int64_t retrain_every, int64_t min_samples,
                       py::object trainer, bool admission, double admit_margin,
                       std::vector<double> admit_arms, int64_t eviction_sample, bool guard, int64_t guard_window,
                       double guard_margin, int64_t guard_cooldown, int64_t max_tracked_keys) {
             AdaptiveParams p;
             p.capacity = capacity;
             p.horizon = horizon;
             p.window = window;
             p.retrain_every = retrain_every;
             p.min_samples = min_samples;
             p.admission = admission;
             p.admit_margin = admit_margin;
             p.admit_arms = std::move(admit_arms);
             p.eviction_sample = eviction_sample;
             p.guard = guard;
             p.guard_window = guard_window;
             p.guard_margin = guard_margin;
             p.guard_cooldown = guard_cooldown;
             FeatureConfig fc;
             fc.windows = std::move(windows);
             fc.phase_window = phase_window;
             return new Core(p, std::move(fc), max_tracked_keys, wrap_trainer(std::move(trainer)));
           }),
           py::arg("capacity"), py::arg("windows"), py::arg("phase_window"), py::arg("horizon"),
           py::arg("window"), py::arg("retrain_every"), py::arg("min_samples"),
           py::arg("trainer"), py::arg("admission"), py::arg("admit_margin"),
           py::arg("admit_arms"), py::arg("eviction_sample"), py::arg("guard"), py::arg("guard_window"),
           py::arg("guard_margin"), py::arg("guard_cooldown"), py::arg("max_tracked_keys"))
      .def(
          "get",
          [](Core& self, const py::object& key, const py::object& default_value) -> py::object {
            const py::object* value = self.get(key_string(key));
            return value != nullptr ? *value : default_value;
          },
          py::arg("key"), py::arg("default") = py::none())
      .def(
          "set",
          [](Core& self, const py::object& key, py::object value, const py::object& weight,
             const py::object& metadata) {
            const int64_t w = positive_weight(weight);
            return self.set(key_string(key), std::move(value), w, cost_of(metadata));
          },
          py::arg("key"), py::arg("value"), py::arg("weight") = 1, py::arg("metadata") = py::none())
      .def("delete", [](Core& self, const py::object& key) { return self.erase(key_string(key)); })
      .def("clear", &Core::clear)
      .def("__len__", &Core::size)
      .def("__contains__",
           [](Core& self, const py::object& key) {
             return PyUnicode_Check(key.ptr()) && self.contains(key_string(key));
           })
      .def_property_readonly("capacity", &Core::capacity)
      .def_property_readonly("current_weight", &Core::current_weight)
      .def("stats",
           [](Core& self) {
             const CacheCounters& c = self.stats();
             return py::module_::import("cachepilot.stats")
                 .attr("CacheStats")(c.hits, c.misses, c.admissions, c.rejections, c.evictions);
           })
      .def("reset_stats", &Core::reset_stats)
      .def("set_scorer",
           [](Core& self, const std::vector<double>& weights, double bias,
              const std::vector<bool>& log_mask) {
             self.set_scorer(scorer_from(weights, bias, log_mask, weights.size()));
           },
           py::arg("weights"), py::arg("bias"), py::arg("log_mask"),
           "Install a pre-trained scorer (also useful in tests).")
      .def(
          "peek_features",
          [](Core& self, const py::object& key, double size, double cost) {
            return self.peek_features(key_string(key), size, cost);
          },
          py::arg("key"), py::arg("size") = 1.0, py::arg("cost") = 1.0,
          "Feature row the key would have if requested next (debugging and tests).")
      .def("adaptive_stats", [](Core& self) {
        const auto s = self.introspect();
        py::dict d;
        d["mode"] = s.mode;
        d["retrains"] = s.retrains;
        d["train_seconds"] = s.train_seconds;
        d["training_rows"] = s.training_rows;
        d["fallbacks"] = s.fallbacks;
        d["tracked_keys"] = s.tracked_keys;
        d["requests"] = s.requests;
        d["admit_margin"] = s.admit_margin;
        return d;
      });
}
