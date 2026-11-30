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
#include <mutex>
#include <optional>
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

class Batch {
 public:
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;
  Batch(const std::string& root, const std::string& text) {
    const Yaml::Node cfg = parseConfig(text);
    threads_ = cfg["num_threads"].As<int>(omp_get_max_threads());
    const int n = cfg["num_envs"].As<int>();
    if (n < 1) throw std::invalid_argument("num_envs must be positive");
    robotResource_.emplace(loadRobotResource(root, cfg));
    envs_.reserve(n);
    for (int i = 0; i < n; ++i) envs_.push_back(std::make_unique<GoalEnv>(root, cfg, &*robotResource_));
  }

  // prop (N,75) lin_vel (N,3) cmd (N,4) critic (N,497) tmap (N,1170)
  void reset(int seed, FloatArray prop, FloatArray linVel, FloatArray cmd, FloatArray critic, FloatArray tmap,
             std::int64_t globalStep = 0) {
    std::lock_guard lock(mutex_);
    Obs obs{view(prop, kPropDim, "prop"), view(linVel, kLinVelDim, "lin_vel"), view(cmd, kCmdDim, "cmd"),
            view(critic, kCriticDim, "critic"), view(tmap, kTeacherMapDim, "tmap")};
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
