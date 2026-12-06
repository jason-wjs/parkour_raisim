// nanobind module loco_native: OpenMP-parallel Batch of GoalEnvs + single-env Probe.
// Batch buffers are caller-owned, C-contiguous float32/bool CPU arrays (NumPy or torch),
// written in place; any shape with the documented per-env element count is accepted.
#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <omp.h>
#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <random>
#include <utility>
#include "Env.hpp"

namespace nb = nanobind;
using namespace nb::literals;
using namespace loco;

using FloatArray = nb::ndarray<float, nb::c_contig, nb::device::cpu>;
using BoolArray = nb::ndarray<bool, nb::c_contig, nb::device::cpu>;
using RowMap = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

template <size_t N>
std::vector<std::string> names(const std::array<std::string_view, N>& a) {
  std::vector<std::string> out;
  for (const auto& name : a) out.emplace_back(name);
  return out;
}

Yaml::Node parseConfig(const std::string& text) {
  Yaml::Node cfg;
  Yaml::Parse(cfg, text);
  return cfg;
}

class SgsScheduler {
 public:
  static constexpr int kLevels = 10;
  static constexpr int kCells = kNumKinds * kLevels;

  explicit SgsScheduler(const Yaml::Node& cfg) {
    const auto& modeNode = cfg["curriculum_mode"];
    const std::string mode = modeNode.IsNone() ? "ratchet" : modeNode.As<std::string>("");
    if (mode != "ratchet" && mode != "sgs_terrain")
      throw std::invalid_argument("curriculum_mode must be 'ratchet' or 'sgs_terrain', got: " + mode);
    enabled_ = mode == "sgs_terrain";
    minLevel_ = cfg["min_init_level"].As<int>(0);
    maxLevel_ = cfg["max_init_level"].As<int>(0);
    fixedKind_ = cfg["fixed_kind"].As<int>(-1);
    fixedLevel_ = cfg["fixed_level"].As<int>(-1);
    target_ = cfg["sgs_target"].As<double>(0.40);
    kappa_ = cfg["sgs_kappa"].As<double>(4.0);
    eps_ = cfg["sgs_eps"].As<double>(0.02);
    window_ = cfg["sgs_window"].As<int>(64);
    minSamples_ = cfg["sgs_min_samples"].As<int>(8);
    frontierMargin_ = cfg["sgs_frontier_margin"].As<int>(1);
    frontierThresh_ = cfg["sgs_frontier_thresh"].As<double>(0.30);
    if (!(target_ > 0. && target_ < 1.)) throw std::invalid_argument("sgs_target must be in (0, 1)");
    if (kappa_ < 0.) throw std::invalid_argument("sgs_kappa must be >= 0");
    if (!(eps_ > 0.)) throw std::invalid_argument("sgs_eps must be > 0");
    if (window_ < 1) throw std::invalid_argument("sgs_window must be >= 1");
    if (minSamples_ < 1) throw std::invalid_argument("sgs_min_samples must be >= 1");
    if (frontierMargin_ < -1) throw std::invalid_argument("sgs_frontier_margin must be >= -1");
    if (!(frontierThresh_ > 0. && frontierThresh_ <= 1.))
      throw std::invalid_argument("sgs_frontier_thresh must be in (0, 1]");
    terrainEnabled_.fill(true);
    terrainWeights_.fill(1.);
    if (const auto& p = cfg["terrain_probs"]; !p.IsNone()) {
      int k = 0;
      for (auto it = p.Begin(); it != p.End() && k < kNumKinds; it++, ++k) {
        const double w = (*it).second.As<double>();
        terrainWeights_[k] = std::max(0., w);
        terrainEnabled_[k] = w > 0.;
      }
    }
    reset(0);
  }

  bool enabled() const { return enabled_; }

  void reset(int seed) {
    rng_.seed(static_cast<std::uint32_t>(seed) ^ 0x517cc1b7u);
    for (int k = 0; k < kNumKinds; ++k)
      for (int l = 0; l < kLevels; ++l) cells_[k][l].reset(window_);
    if (enabled_) rebuild();
  }

  void record(int kind, int level, bool success) {
    if (!enabled_ || kind < 0 || kind >= kNumKinds || level < 0 || level >= kLevels) return;
    cells_[kind][level].push(success ? 1 : 0);
  }

  void rebuild() {
    weights_.fill(0.);
    frontiers_.fill(minLevel_ - 1);
    double kindWeightSum = 0.;
    for (int k = 0; k < kNumKinds; ++k) {
      if (!terrainEnabled_[k] || (fixedKind_ >= 0 && k != fixedKind_)) continue;
      kindWeightSum += terrainWeights_[k];
    }
    for (int k = 0; k < kNumKinds; ++k) {
      if (!terrainEnabled_[k]) continue;
      if (fixedKind_ >= 0 && k != fixedKind_) continue;
      const int lo = (fixedLevel_ >= 0) ? fixedLevel_ : (k == kFlat ? 0 : minLevel_);
      const int hi = (fixedLevel_ >= 0) ? fixedLevel_ : (k == kFlat ? 0 : maxLevel_);
      int frontier = lo - 1;
      for (int l = lo; l <= hi; ++l) {
        const auto& c = cells_[k][l];
        if (c.count >= minSamples_ && c.rate() >= frontierThresh_) frontier = l;
      }
      frontiers_[k] = frontier;
      const int maxAllowed = (frontierMargin_ < 0 || fixedLevel_ >= 0)
                                 ? hi
                                 : std::min(hi, std::max(lo, frontier) + frontierMargin_);
      double kSum = 0.;
      for (int l = lo; l <= hi; ++l) {
        const auto& c = cells_[k][l];
        double p = target_;
        if (c.count >= minSamples_) {
          const double r = c.rate();
          if (l > maxAllowed && r < 0.10) continue;
          p = (frontierMargin_ >= 0 && l == frontier + 1) ? std::max(r, 0.25) : r;
        }
        const double w = std::pow(p + eps_, kappa_ * target_) * std::pow(1. - p + eps_, kappa_ * (1. - target_));
        weights_[k * kLevels + l] = w;
        kSum += w;
      }
      // Per-terrain factorization: each terrain keeps its terrain_probs mass; SGS only reweights its levels.
      const double mass = kindWeightSum > 0. ? (terrainWeights_[k] / kindWeightSum) : 0.;
      if (kSum > 0.) {
        for (int l = lo; l <= hi; ++l) weights_[k * kLevels + l] = (weights_[k * kLevels + l] / kSum) * mass;
      } else if (mass > 0.) {
        const double u = mass / double(hi - lo + 1);
        for (int l = lo; l <= hi; ++l) weights_[k * kLevels + l] = u;
      }
    }
    double acc = 0.;
    for (int i = 0; i < kCells; ++i) {
      acc += weights_[i];
      cdf_[i] = acc;
    }
    cdf_.back() = 1.;
  }

  std::pair<int, int> sample() {
    const double u = std::uniform_real_distribution<double>(0., 1.)(rng_);
    const auto it = std::lower_bound(cdf_.begin(), cdf_.end(), u);
    const int idx = std::min(kCells - 1, int(it - cdf_.begin()));
    return {idx / kLevels, idx % kLevels};
  }

  nb::dict summary() const {
    nb::dict out;
    out["enabled"] = enabled_;
    nb::list frontiers, kindProb, cellRate, cellProb, cellCount;
    for (int k = 0; k < kNumKinds; ++k) {
      frontiers.append(frontiers_[k]);
      double kp = 0.;
      nb::list rr, pp, cc;
      for (int l = 0; l < kLevels; ++l) {
        const double w = weights_[k * kLevels + l];
        kp += w;
        rr.append(cells_[k][l].count > 0 ? cells_[k][l].rate() : -1.);
        pp.append(w);
        cc.append(cells_[k][l].count);
      }
      kindProb.append(kp);
      cellRate.append(rr);
      cellProb.append(pp);
      cellCount.append(cc);
    }
    out["frontiers"] = frontiers;
    out["kind_prob"] = kindProb;
    out["cell_rate"] = cellRate;
    out["cell_prob"] = cellProb;
    out["cell_count"] = cellCount;
    return out;
  }

 private:
  struct Ring {
    std::vector<uint8_t> buf;
    int head = 0, count = 0, sum = 0;
    void reset(int cap) { buf.assign(cap, 0); head = count = sum = 0; }
    void push(uint8_t v) {
      if (count < int(buf.size())) {
        buf[head] = v;
        sum += v;
        ++count;
      } else {
        sum -= buf[head];
        buf[head] = v;
        sum += v;
      }
      head = (head + 1) % int(buf.size());
    }
    double rate() const { return count > 0 ? double(sum) / double(count) : 0.; }
  };

  bool enabled_ = false;
  int minLevel_ = 0, maxLevel_ = 0, fixedKind_ = -1, fixedLevel_ = -1;
  int window_ = 64, minSamples_ = 8, frontierMargin_ = 1;
  double target_ = 0.40, kappa_ = 4.0, eps_ = 0.02, frontierThresh_ = 0.30;
  std::array<bool, kNumKinds> terrainEnabled_{};
  std::array<double, kNumKinds> terrainWeights_{};
  std::array<std::array<Ring, kLevels>, kNumKinds> cells_{};
  std::array<int, kNumKinds> frontiers_{};
  std::array<double, kCells> weights_{};
  std::array<double, kCells> cdf_{};
  std::mt19937 rng_;
};

class Batch {
 public:
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;
  Batch(const std::string& root, const std::string& text)
      : sgs_(parseConfig(text)) {
    const Yaml::Node cfg = parseConfig(text);
    threads_ = cfg["num_threads"].As<int>(omp_get_max_threads());
    const int n = cfg["num_envs"].As<int>();
    if (n < 1) throw std::invalid_argument("num_envs must be positive");
    robotResource_.emplace(loadRobotResource(root, cfg));
    envs_.reserve(n);
    for (int i = 0; i < n; ++i) envs_.push_back(std::make_unique<GoalEnv>(root, cfg, &*robotResource_));
    nextTasks_.resize(n);
  }

  // prop (N,75) lin_vel (N,3) cmd (N,4) critic (N,497) tmap (N,1170)
  void reset(int seed, FloatArray prop, FloatArray linVel, FloatArray cmd, FloatArray critic, FloatArray tmap,
             std::int64_t globalStep = 0) {
    std::lock_guard lock(mutex_);
    Obs obs{view(prop, kPropDim, "prop"), view(linVel, kLinVelDim, "lin_vel"), view(cmd, kCmdDim, "cmd"),
            view(critic, kCriticDim, "critic"), view(tmap, kTeacherMapDim, "tmap")};
    if (sgs_.enabled()) {
      sgs_.reset(seed);
      for (size_t i = 0; i < envs_.size(); ++i) nextTasks_[i] = sgs_.sample();
      parallel([&](int i) {
        envs_[i]->setGlobalStep(globalStep);
        envs_[i]->setSeed(seed + i);
        envs_[i]->resetTask(nextTasks_[i].first, nextTasks_[i].second);
        obs.write(i, *envs_[i]);
      });
      return;
    }
    parallel([&](int i) {
      envs_[i]->setGlobalStep(globalStep);
      envs_[i]->setSeed(seed + i);
      envs_[i]->reset();
      obs.write(i, *envs_[i]);
    });
  }

  // actions (N,23) -> rewards_k (N,kNumRewards), done/truncated (N,), observations, metrics (N,kNumMetrics).
  // Done envs are reset automatically; metrics hold their terminal values.
  void step(FloatArray actions, FloatArray rewards, BoolArray done, BoolArray truncated, FloatArray prop,
            FloatArray linVel, FloatArray cmd, FloatArray critic, FloatArray tmap, FloatArray metrics,
            std::int64_t globalStep) {
    std::lock_guard lock(mutex_);
    RowMap A = view(actions, kNumJoints, "actions"), R = view(rewards, kNumRewards, "rewards_k"),
                 M = view(metrics, kNumMetrics, "metrics");
    if (done.size() != envs_.size() || truncated.size() != envs_.size())
      throw std::invalid_argument("done/truncated must have num_envs elements");
    Obs obs{view(prop, kPropDim, "prop"), view(linVel, kLinVelDim, "lin_vel"), view(cmd, kCmdDim, "cmd"),
            view(critic, kCriticDim, "critic"), view(tmap, kTeacherMapDim, "tmap")};
    bool* d = done.data();
    bool* t = truncated.data();
    if (!sgs_.enabled()) {
      parallel([&](int i) {
        GoalEnv& e = *envs_[i];
        e.setGlobalStep(globalStep);
        R.row(i) = e.step(A.row(i).transpose().cast<double>()).cast<float>().transpose();
        d[i] = e.done();
        t[i] = e.timeout() && !e.terminated();
        M.row(i) = e.metrics().cast<float>().transpose();
        if (d[i]) e.reset();
        obs.write(i, e);
      });
      return;
    }
    parallel([&](int i) {
      GoalEnv& e = *envs_[i];
      e.setGlobalStep(globalStep);
      R.row(i) = e.step(A.row(i).transpose().cast<double>()).cast<float>().transpose();
      d[i] = e.done();
      t[i] = e.timeout() && !e.terminated();
      M.row(i) = e.metrics().cast<float>().transpose();
      if (!d[i]) obs.write(i, e);
    });
    bool anyEnded = false;
    for (size_t i = 0; i < envs_.size(); ++i) {
      if (!d[i]) continue;
      const GoalEnv& e = *envs_[i];
      if (!e.standGoal()) {
        sgs_.record(e.kind(), e.episodeLevel(), e.success());
        anyEnded = true;
      }
    }
    if (anyEnded) sgs_.rebuild();
    bool anyDone = false;
    for (size_t i = 0; i < envs_.size(); ++i) {
      if (!d[i]) continue;
      nextTasks_[i] = sgs_.sample();
      anyDone = true;
    }
    if (anyDone) {
      parallel([&](int i) {
        if (!d[i]) return;
        GoalEnv& e = *envs_[i];
        e.resetTask(nextTasks_[i].first, nextTasks_[i].second);
        obs.write(i, e);
      });
    }
  }

  nb::dict sgsSummary() const {
    std::lock_guard lock(mutex_);
    return sgs_.summary();
  }

  // lidar_em (N, 201*101), lidar_pose / base_pose (N,4) = [x, y, z, yaw]
  void scanLidar(FloatArray em, FloatArray lidarPose, FloatArray basePose) {
    std::lock_guard lock(mutex_);
    RowMap E = view(em, kLidarCells, "lidar_em"), L = view(lidarPose, 4, "lidar_pose"),
                 B = view(basePose, 4, "base_pose");
    if (!envs_[0]->lidarEnabled()) throw std::runtime_error("scan_lidar requires enable_lidar: true");
    parallel([&](int i) { envs_[i]->scanLidar(&E(i, 0), &L(i, 0), &B(i, 0)); });
  }

  void getBasePose(FloatArray basePose) {
    std::lock_guard lock(mutex_);
    RowMap B = view(basePose, 4, "base_pose");
    for (size_t i = 0; i < envs_.size(); ++i) B.row(i) = envs_[i]->basePose().cast<float>().transpose();
  }

  size_t numEnvs() const { return envs_.size(); }

 private:
  struct Obs {
    RowMap prop, linVel, cmd, critic, tmap;
    void write(int i, const GoalEnv& e) {
      prop.row(i) = e.prop().cast<float>().transpose();
      linVel.row(i) = e.linVel().cast<float>().transpose();
      cmd.row(i) = e.cmd().cast<float>().transpose();
      critic.row(i) = e.criticObs().cast<float>().transpose();
      tmap.row(i) = e.teacherMap().cast<float>().transpose();
    }
  };

  RowMap view(FloatArray& a, int cols, const char* name) const {
    if (a.size() != envs_.size() * size_t(cols))
      throw std::invalid_argument(std::string(name) + " must have num_envs * " + std::to_string(cols) + " float32 elements");
    return RowMap(a.data(), Eigen::Index(envs_.size()), cols);
  }

  template <class F>
  void parallel(F&& f) {
    const int n = int(envs_.size());
#pragma omp parallel for schedule(static) num_threads(threads_)
    for (int i = 0; i < n; ++i) f(i);
  }

  int threads_ = 1;
  mutable std::mutex mutex_;
  SgsScheduler sgs_;
  std::vector<std::pair<int, int>> nextTasks_;
  std::optional<raisim::ArticulatedSystemResource> robotResource_;
  std::vector<std::unique_ptr<GoalEnv>> envs_;
};

NB_MODULE(loco_native, m) {
  m.attr("NUM_JOINTS") = kNumJoints;
  m.attr("PROP_DIM") = kPropDim;
  m.attr("LIN_VEL_DIM") = kLinVelDim;
  m.attr("CMD_DIM") = kCmdDim;
  m.attr("CRITIC_DIM") = kCriticDim;
  m.attr("NUM_CONTACTS") = kNumContacts;
  m.attr("MAP_ROWS") = kMapRows;
  m.attr("MAP_COLS") = kMapCols;
  m.attr("TEACHER_MAP_DIM") = kTeacherMapDim;
  m.attr("NUM_REWARDS") = kNumRewards;
  m.attr("NUM_METRICS") = kNumMetrics;
  m.attr("LIDAR_ROWS") = kLidarRows;
  m.attr("LIDAR_COLS") = kLidarCols;
  m.attr("NUM_TERRAINS") = int(kNumKinds);

  using G = nb::call_guard<nb::gil_scoped_release>;
  nb::class_<Batch>(m, "Batch")
      .def(nb::init<std::string, std::string>(), "root"_a, "yaml_text"_a)
      .def("reset", &Batch::reset, G(), "seed"_a, "prop"_a, "lin_vel"_a, "cmd"_a, "critic"_a, "tmap"_a,
           "global_step"_a = 0)
      .def("step", &Batch::step, G(), "actions"_a, "rewards_k"_a, "done"_a, "truncated"_a, "prop"_a, "lin_vel"_a,
           "cmd"_a, "critic"_a, "tmap"_a, "metrics"_a, "global_step"_a)
      .def("scan_lidar", &Batch::scanLidar, G(), "lidar_em"_a, "lidar_pose"_a, "base_pose"_a)
      .def("get_base_pose", &Batch::getBasePose, "base_pose"_a)
      .def("sgs_summary", &Batch::sgsSummary)
      .def_prop_ro("num_envs", &Batch::numEnvs)
      .def_static("reward_names", [] { return names(kRewardNames); })
      .def_static("metric_names", [] { return names(kMetricNames); });

  nb::class_<GoalEnv>(m, "Probe")
      .def("__init__", [](GoalEnv* self, const std::string& root, const std::string& text) {
        new (self) GoalEnv(root, parseConfig(text));
      }, "root"_a, "yaml_text"_a)
      .def("reset", &GoalEnv::reset)
      .def("set_seed", &GoalEnv::setSeed, "seed"_a)
      .def("set_terrain", &GoalEnv::setTerrain, "kind"_a, "level"_a)
      .def("set_goal", &GoalEnv::setGoal, "x"_a, "y"_a, "yaw"_a)
      .def("set_global_step", &GoalEnv::setGlobalStep, "global_step"_a)
      .def("step", [](GoalEnv& e, const Eigen::VectorXd& a) { return Eigen::VectorXd(e.step(a)); }, "action"_a)
      .def("prop", &GoalEnv::prop)
      .def("lin_vel", &GoalEnv::linVel)
      .def("cmd", &GoalEnv::cmd)
      .def("critic_obs", &GoalEnv::criticObs)
      .def("teacher_map", &GoalEnv::teacherMap)
      .def("metrics", &GoalEnv::metrics)
      .def("state", &GoalEnv::state)
      .def("velocity", &GoalEnv::velocity)
      .def("set_state", &GoalEnv::setState, "q"_a, "v"_a)
      .def("surfaces", &GoalEnv::surfaces)
      .def("height_at", &GoalEnv::heightAt, "x"_a, "y"_a)
      .def("scan_lidar", [](GoalEnv& e) {
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> em(kLidarRows, kLidarCols);
        Eigen::Vector4f lidarPose, basePose;
        e.scanLidar(em.data(), lidarPose.data(), basePose.data());
        return std::make_tuple(em, lidarPose, basePose);
      })
      .def("base_pose", &GoalEnv::basePose)
      .def("applied_torque", &GoalEnv::appliedTorque)
      .def("failed", &GoalEnv::terminated)
      .def("timeout", &GoalEnv::timeout)
      .def("nominal", &GoalEnv::nominal)
      .def_static("joint_names", [] { return names(kJointNames); })
      .def_static("contact_names", [] { return names(kContactNames); })
      .def_static("reward_names", [] { return names(kRewardNames); })
      .def_static("metric_names", [] { return names(kMetricNames); });
}
