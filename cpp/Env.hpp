#pragma once
// GoalEnv: one G1 goal-reaching environment (own RaiSim world, terrain, rewards,
// terminations, curriculum, observations and Mid-360 lidar simulation).
#include <raisim/World.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "RobotSpec.hpp"
#include "Terrain.hpp"
#include "Yaml.hpp"

namespace loco {

using RayTable = std::vector<Eigen::Vector3f>;

// Loads a C-ordered (N, 3) float32/float64 .npy once per path; envs sharing a path reuse it.
inline std::shared_ptr<const RayTable> loadRayTable(const std::string& path) {
  static std::mutex mutex;
  static std::unordered_map<std::string, std::shared_ptr<const RayTable>> cache;
  std::error_code ec;
  const std::string key = std::filesystem::weakly_canonical(path, ec).string();
  const std::string& cacheKey = ec ? path : key;
  std::lock_guard lock(mutex);
  if (const auto it = cache.find(cacheKey); it != cache.end()) return it->second;
  std::ifstream in(path, std::ios::binary);
  char magic[8];
  if (!in.read(magic, 8) || std::string_view(magic, 6) != "\x93NUMPY") throw std::runtime_error("Not an .npy file: " + path);
  std::uint32_t length = 0;
  in.read(reinterpret_cast<char*>(&length), magic[6] == 1 ? 2 : 4);
  std::string header(length, ' ');
  in.read(header.data(), length);
  const bool f8 = header.find("'<f8'") != std::string::npos;
  const auto shape = header.find("'shape': (");
  if ((!f8 && header.find("'<f4'") == std::string::npos) || header.find("'fortran_order': False") == std::string::npos ||
      shape == std::string::npos || header.find(", 3)", shape) == std::string::npos)
    throw std::runtime_error("Expected a C-ordered (N, 3) float array in " + path);
  const size_t n = std::stoul(header.substr(shape + 10));
  std::vector<double> f64(f8 ? 3 * n : 0);
  auto table = std::make_shared<RayTable>(n);
  if (f8) in.read(reinterpret_cast<char*>(f64.data()), f64.size() * sizeof(double));
  else in.read(reinterpret_cast<char*>(table->data()), n * sizeof(Eigen::Vector3f));
  if (!in || n < size_t(kLidarPointsPerFrame)) throw std::runtime_error("Truncated ray table " + path);
  if (f8) for (size_t i = 0; i < n; ++i) (*table)[i] = Eigen::Vector3d(&f64[3 * i]).cast<float>();
  return cache[cacheKey] = table;
}

// Strict scalar parse: Yaml::Node::As<double> silently falls back to its default on garbage.
inline double parseFinite(const Yaml::Node& node, const std::string& what) {
  const std::string s = node.IsScalar() ? node.As<std::string>("") : "";
  char* end = nullptr;
  const double v = s.empty() ? 0. : std::strtod(s.c_str(), &end);
  if (s.empty() || end == s.c_str() || *end != '\0' || !std::isfinite(v))
    throw std::invalid_argument(what + " must be a finite number, got '" + s + "'");
  return v;
}

inline double yawOf(const Eigen::Matrix3d& R) { return std::atan2(R(1, 0), R(0, 0)); }
inline Eigen::Matrix2d yawRot(double yaw) { return Eigen::Rotation2Dd(yaw).toRotationMatrix(); }

inline std::mutex& activationMutex() {
  static std::mutex mutex;
  return mutex;
}

inline void setActivationKeyLocked(const std::string& root) {
  static std::string loaded;
  const std::string key = root + "/license_probe/activation.raisim";
  if (loaded != key) {
    raisim::World::setActivationKey(key);
    loaded = key;
  }
}

inline std::string resolveRobotPath(const std::string& root, const Yaml::Node& cfg) {
  const auto& node = cfg["robot_file"];
  const std::string file = node.IsNone() ? "g1_sparse.urdf" : node.As<std::string>("");
  if (file.empty()) throw std::invalid_argument("robot_file must be a non-empty filename");
  const std::string path = root + "/assets/g1/" + file;
  if (!std::filesystem::is_regular_file(path))
    throw std::invalid_argument("Robot URDF not found: " + path);
  return path;
}

inline raisim::ArticulatedSystemResource loadRobotResource(const std::string& root, const Yaml::Node& cfg) {
  const std::string path = resolveRobotPath(root, cfg);
  {
    std::lock_guard lock(activationMutex());
    setActivationKeyLocked(root);
  }
  raisim::ArticulatedSystemOption options;
  options.convexifyCollisionMeshes = false;
  return raisim::ArticulatedSystemResource::load(path, "", {}, options);
}

class GoalEnv {
 public:
  using Vec = Eigen::VectorXd;
  enum Termination { kGravity, kHipAcc, kIllegalContact, kPit, kStagnation, kNonFinite, kNumTerminations };

  GoalEnv(const std::string& root, const Yaml::Node& cfg,
          const raisim::ArticulatedSystemResource* sharedRobot = nullptr)
      : world_(makeWorld(root)), terrain_(*world_) {
    simDt_ = cfg["sim_dt"].As<double>(0.005);
    decimation_ = cfg["decimation"].As<int>(4);
    controlDt_ = simDt_ * decimation_;
    episodeSeconds_ = cfg["episode_seconds"].As<double>(16.);
    actionScale_ = cfg["action_scale"].As<double>(.25);
    actionClip_ = cfg["action_clip"].As<double>(10.);
    const auto& profileNode = cfg["actuator_profile"];
    const std::string profile = profileNode.IsNone() ? "g1_35nm" : profileNode.As<std::string>("");
    if (profile == "ame2_50nm") {
      effort_ = {88, 88, 88, 139, 50, 50, 88, 88, 88, 139, 50, 50, 88, 50, 50, 25, 25, 25, 25, 25, 25, 25, 25};
      velLimit_ = {32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 37, 37, 37, 37, 37, 37, 37, 37, 37, 37};
    } else if (profile != "g1_35nm") {
      throw std::invalid_argument("Unknown actuator_profile: " + profile);
    }
    auto initialLevel = [&](const char* key) {
      const auto& node = cfg[key];
      const double level = node.IsNone() ? 0. : parseFinite(node, key);
      if (level < 0. || level > 9. || level != std::floor(level))
        throw std::invalid_argument(std::string(key) + " must be an integer in [0, 9]");
      return static_cast<int>(level);
    };
    minInitLevel_ = initialLevel("min_init_level");
    maxInitLevel_ = initialLevel("max_init_level");
    if (minInitLevel_ > maxInitLevel_) throw std::invalid_argument("min_init_level exceeds max_init_level");
    curriculum_ = cfg["curriculum"].As<bool>(true);
    fixedKind_ = cfg["fixed_kind"].As<int>(-1);
    fixedLevel_ = cfg["fixed_level"].As<int>(-1);
    randomize_ = cfg["randomize"].As<bool>(false);
    curriculumSteps_ = cfg["curriculum_steps"].As<double>(48000.);
    airTimeAnnealSteps_ = cfg["air_time_anneal_steps"].As<double>(0.);
    airTimeTarget_ = cfg["air_time_target"].As<double>(.24);
    move2goalVmax_ = cfg["move2goal_vmax"].As<double>(1.05);
    if (!(move2goalVmax_ > .1)) throw std::invalid_argument("move2goal_vmax must be > 0.1");
    obsBiomechFloor_ = cfg["obs_biomech_floor"].IsNone() ? 1. : parseFinite(cfg["obs_biomech_floor"], "obs_biomech_floor");
    if (obsBiomechFloor_ < 0. || obsBiomechFloor_ > 1.)
      throw std::invalid_argument("obs_biomech_floor must be in [0, 1]");
    auto nonnegative = [&](const char* key, double fallback) {
      const auto& node = cfg[key];
      const double v = node.IsNone() ? fallback : parseFinite(node, key);
      if (v < 0.) throw std::invalid_argument(std::string(key) + " must be >= 0");
      return v;
    };
    obsM2gGain_ = nonnegative("obs_m2g_gain", 0.);
    const auto& relaxNode = cfg["obs_waist_pitch_relax"];
    const std::string relax = relaxNode.IsNone() ? "false" : relaxNode.As<std::string>("");
    if (relax != "true" && relax != "false") throw std::invalid_argument("obs_waist_pitch_relax must be a bool");
    obsWaistPitchRelax_ = relax == "true";
    obsScanLow_ = nonnegative("obs_scan_low", .16);
    footEdgeCoef_ = nonnegative("foot_edge_coef", 0.);
    footEdgeMargin_ = nonnegative("foot_edge_margin", .05);
    if (footEdgeCoef_ > 0. && footEdgeMargin_ == 0.)
      throw std::invalid_argument("foot_edge_margin must be > 0 when foot_edge_coef > 0");
    footEdgeDrop_ = nonnegative("foot_edge_drop", .06);
    if (footEdgeDrop_ == 0.) throw std::invalid_argument("foot_edge_drop must be > 0");
    tmapDriftXy_ = nonnegative("tmap_drift_xy", 0.);
    kneeShapeCoef_ = nonnegative("knee_shape_coef", 0.);
    move2goalObsVmax_ = cfg["move2goal_obs_vmax"].IsNone() ? 0. : parseFinite(cfg["move2goal_obs_vmax"], "move2goal_obs_vmax");
    if (move2goalObsVmax_ != 0. && move2goalObsVmax_ < move2goalVmax_)
      throw std::invalid_argument("move2goal_obs_vmax must be 0 or >= move2goal_vmax");
    move2goalPolishScale_ = cfg["move2goal_polish_scale"].As<double>(1.);
    freeArmSwing_ = cfg["free_arm_swing"].As<bool>(false);
    actionJerkCoef_ = cfg["action_jerk_coef"].As<double>(0.);
    polishInitScale_ = cfg["polish_init_scale"].As<double>(1.);
    polishStartSteps_ = cfg["polish_start_steps"].As<double>(0.);
    polishEndSteps_ = cfg["polish_end_steps"].As<double>(0.);
    baseZ0_ = cfg["base_z0"].IsNone() ? kBaseZ0 : parseFinite(cfg["base_z0"], "base_z0");
    if (!(baseZ0_ > .2)) throw std::invalid_argument("base_z0 must be > 0.2");
    assistMaxForce_ = cfg["assist_max_force"].As<double>(0.);
    assistSteps_ = cfg["assist_steps"].As<double>(0.);
    standProb_ = cfg["stand_prob"].As<double>(.1);
    lidarRays_ = cfg["lidar_rays_per_scan"].As<int>(4000);
    if (lidarRays_ < 1 || lidarRays_ > kLidarPointsPerFrame) throw std::invalid_argument("lidar_rays_per_scan must be 1..20000");
    terrainProbs_.fill(1.);
    if (const auto& p = cfg["terrain_probs"]; !p.IsNone()) {
      if (p.Size() != size_t(kNumKinds))
        throw std::invalid_argument("terrain_probs needs " + std::to_string(kNumKinds) + " entries");
      int k = 0;
      for (auto it = p.Begin(); it != p.End() && k < kNumKinds; it++, ++k) terrainProbs_[k] = (*it).second.As<double>();
    }
    weights_.fill(0.);
    const auto& rewardWeights = cfg["reward_weights"];
    for (auto it = rewardWeights.Begin(); it != rewardWeights.End(); it++) {
      const auto [key, node] = *it;
      const auto name = std::find(kRewardNames.begin(), kRewardNames.end(), key);
      if (name == kRewardNames.end()) throw std::invalid_argument("Unknown reward term: " + key);
      weights_[name - kRewardNames.begin()] = node.As<double>();
    }
    if (cfg["enable_lidar"].As<bool>(false)) rays_ = loadRayTable(root + "/assets/neural_map/mid360_raydirs.npy");

    world_->setTimeStep(simDt_);
    if (sharedRobot) {
      robot_ = world_->addArticulatedSystem(*sharedRobot, raisim::CollisionGroup(1), raisim::CollisionGroup(-1));
    } else {
      const std::string path = resolveRobotPath(root, cfg);
      raisim::ArticulatedSystemOption options;
      options.convexifyCollisionMeshes = false;
      robot_ = world_->addArticulatedSystem(path, "", {}, raisim::CollisionGroup(1), raisim::CollisionGroup(-1), options);
    }
    robot_->setControlMode(raisim::ControlMode::FORCE_AND_TORQUE);
    validateRobot();
    if (profile == "ame2_50nm") {
      // Update the simulator's URDF clamps as well as the DC motor envelope.
      Vec upper = robot_->getActuationUpperLimits().e(), lower = robot_->getActuationLowerLimits().e();
      auto velocity = robot_->getJointVelocityLimits();
      for (int j = 0; j < kNumJoints; ++j) {
        upper[6 + j] = effort_[j];
        lower[6 + j] = -effort_[j];
        velocity[1 + j] = velLimit_[j];  // floating root followed by the validated movable joints
      }
      robot_->setActuationLimits(upper, lower);
      robot_->setJointVelocityLimits(velocity);
    }
    resolveBodies();
    q0_.setZero(kGcDim);
    q0_[2] = baseZ0_;
    q0_[3] = 1.;
    for (int j = 0; j < kNumJoints; ++j) q0_[7 + j] = kQ0[j];
    if (const auto& q0 = cfg["q0"]; !q0.IsNone()) {
      if (!q0.IsSequence() || q0.Size() != size_t(kNumJoints))
        throw std::invalid_argument("q0 must be a sequence of " + std::to_string(kNumJoints) + " numbers");
      int j = 0;
      for (auto it = q0.Begin(); it != q0.End(); it++, ++j) {
        const double v = parseFinite((*it).second, "q0[" + std::to_string(j) + "]");
        if (v < lower_[j] || v > upper_[j])
          throw std::invalid_argument("q0[" + std::to_string(j) + "] = " + std::to_string(v) + " is outside the "
                                      + std::string(kJointNames[j]) + " limits");
        q0_[7 + j] = v;
      }
    }
    torsoMass0_ = robot_->getMass()[slotBody_[slot::kTorso]];
    torsoCom0_ = robot_->getBodyCOM_B()[slotBody_[slot::kTorso]].e();
    tau_.setZero(kGvDim);
    action_.setZero(kNumJoints);
    prevAction_.setZero(kNumJoints);
    prevPrevAction_.setZero(kNumJoints);
    rewards_.setZero(kNumRewards);
    metrics_.setZero(kNumMetrics);
    contactState_.setZero(kNumContacts);
    prop_.setZero(kPropDim);
    cmd_.setZero(kCmdDim);
    cmdRaw_.setZero(kCmdDim);
    critic_.setZero(kCriticDim);
    tmap_.setZero(kTeacherMapDim);
    setSeed(0);
    reset();
  }
  GoalEnv(const GoalEnv&) = delete;
  GoalEnv& operator=(const GoalEnv&) = delete;

  void setSeed(int seed) {
    rng_.seed(seed);
    driftRng_.seed(static_cast<std::uint32_t>(seed) ^ 0x9e3779b9u);
    std::uniform_int_distribution<int> initLevel(minInitLevel_, maxInitLevel_);
    for (int& level : levels_) level = initLevel(rng_);
    emas_.fill(0.);
  }
  void setTerrain(int kind, int level) { fixedKind_ = kind; fixedLevel_ = level; curriculum_ = false; }
  void setGlobalStep(std::int64_t step) { globalStep_ = step; }
  void setGoal(double x, double y, double yaw) {
    goal_ = {x, y, terrain_.heightAt(x, y), wrapAngle(yaw)};
    standGoal_ = goalDelta().norm() < 1.0;
    updateObservation();
  }

  void reset() {
    kind_ = fixedKind_ >= 0 ? fixedKind_
                            : std::discrete_distribution<int>(terrainProbs_.begin(), terrainProbs_.end())(rng_);
    if (kind_ < 0 || kind_ >= kNumKinds)
      throw std::invalid_argument("terrain kind must be 0.." + std::to_string(kNumKinds - 1));
    episodeLevel_ = fixedLevel_ >= 0 ? fixedLevel_ : levels_[kind_];
    terrain_.build(kind_, episodeLevel_, rng_);
    pitZ_ = terrain_.minTop() - .5;
    randomizeDynamics();
    const double frac = progress();
    const double yaw = uniform(-1., 1.) * kPi * frac;
    const double cone = (terrain_.directional() ? 10. + 35. * frac : 10. + 170. * frac) * kPi / 180.;
    Vec q = q0_, v = Vec::Zero(kGvDim);
    if (randomize_) {
      q[0] = uniform(-.2, .2);
      q[1] = uniform(-.2, .2);
      for (int i = 0; i < 3; ++i) v[i] = uniform(-.3, .3);
      for (int i = 3; i < 6; ++i) v[i] = uniform(-.3, .3);
      for (int j = 0; j < kNumJoints; ++j) q[7 + j] = std::clamp(q0_[7 + j] * uniform(.6, 1.4), lower_[j], upper_[j]);
    }
    q[2] = terrain_.heightAt(q[0], q[1]) + baseZ0_;
    q[3] = std::cos(.5 * yaw);
    q[6] = std::sin(.5 * yaw);
    tau_.setZero();
    robot_->setState(q, v);
    robot_->setGeneralizedForce(tau_);
    goal_ = terrain_.sampleSafeGoal(q[0], q[1], yaw, cone, standProb_, rng_);
    standGoal_ = (Eigen::Vector2d(goal_.x, goal_.y) - q.head<2>()).norm() < 1.0;
    action_.setZero();
    prevAction_.setZero();
    prevPrevAction_.setZero();
    elapsed_ = 0.;
    terminated_ = success_ = false;
    term_.fill(false);
    contactTime_.fill(0.);
    airTime_.fill(0.);
    prevSubContact_.fill(true);
    hadSupported_.fill(false);
    lastTouchdownFoot_ = -1;
    contactState_.setZero();
    rewards_.setZero();
    prevDq_ = v.tail(kNumJoints);
    for (int i = 0; i < kNumContacts; ++i) {
      prevBodyPos_[i] = bodyPos(i);
      prevBodyVel_[i] = bodyVel(i);
    }
    for (int k = 0; k < 2; ++k) prevFootVel_[k] = bodyVel(slot::kFoot[k]);
    accBlankSteps_ = 2;
    nextPush_ = uniform(5., 8.);
    stagnationT_ = 0.;
    anchor_ = q.head<2>();
    if (rays_) lidarFrame_ = std::uniform_int_distribution<int>(0, int(rays_->size() / kLidarPointsPerFrame) - 1)(rng_);
    if (randomize_ && tmapDriftXy_ > 0.) {
      std::uniform_real_distribution<double> dxy(-tmapDriftXy_, tmapDriftXy_);
      tmapDrift_ = Eigen::Vector2d(dxy(driftRng_), dxy(driftRng_));
    } else {
      tmapDrift_.setZero();
    }
    updateKinematics();
    updateObservation();
    writeMetrics();
  }

  // Advances one control step. Returns per-term rewards: weight * raw * control_dt (IsaacLab
  // convention; e.g. early_termination weight -500 gives a one-step spike of -10).
  const Vec& step(const Eigen::Ref<const Vec>& action) {
    prevPrevAction_ = prevAction_;
    prevAction_ = action_;
    action_ = action.cwiseMax(-actionClip_).cwiseMin(actionClip_);
    target_ = q0_.tail(kNumJoints) + actionScale_ * (delay_ ? prevAction_ : action_);
    target_ = target_.cwiseMax(lower_).cwiseMin(upper_);
    if (randomize_ && elapsed_ >= nextPush_) push();
    StepStats st;
    for (int s = 0; s < decimation_; ++s) substep(st);
    elapsed_ += controlDt_;
    updateKinematics();
    // Control-step body acceleration (AME-2 BodyAccelerationSensor: pos FD -> vel FD over controlDt).
    for (int i = 0; i < kNumContacts; ++i) {
      const Eigen::Vector3d pNow = bodyPos(i);
      const Eigen::Vector3d vAvg = (pNow - prevBodyPos_[i]) / controlDt_;
      const Eigen::Vector3d acc = accBlankSteps_ > 0 ? Eigen::Vector3d(0., 0., 0.) : Eigen::Vector3d((vAvg - prevBodyVel_[i]) / controlDt_);
      prevBodyPos_[i] = pNow;
      prevBodyVel_[i] = vAvg;
      st.bodyAcc += acc.norm();
      if (i == slot::kHipPitch[0] && st.footContact[0]) st.hipAcc = std::max(st.hipAcc, std::abs(acc.z()));
      if (i == slot::kHipPitch[1] && st.footContact[1]) st.hipAcc = std::max(st.hipAcc, std::abs(acc.z()));
    }
    if (accBlankSteps_ > 0) --accBlankSteps_;
    // Control-step joint regularization & torque limits (exact IsaacLab post-decimation semantics).
    const Vec dqNow = robot_->getGeneralizedVelocity().e().tail(kNumJoints);
    const Vec ddq = (dqNow - prevDq_) / controlDt_;
    st.jointReg = dqNow.squaredNorm() + .01 * tau_.tail(kNumJoints).squaredNorm() + .001 * ddq.squaredNorm();
    for (int j = 0; j < kNumJoints; ++j)
      st.torqueExcess += std::max(std::abs(tau_[6 + j]) - .9 * effort_[j], 0.);
    prevDq_ = dqNow;
    for (int i = 0; i < kNumContacts; ++i) contactState_[i] = st.fMean[i] > kContactForce;
    checkTermination(st);
    updateObservation();
    computeRewards(st);
    if (done()) finishEpisode();
    writeMetrics();
    return rewards_;
  }

  bool terminated() const { return terminated_; }
  bool timeout() const { return elapsed_ >= episodeSeconds_ - 1e-9; }
  bool done() const { return terminated_ || timeout(); }

  const Vec& prop() const { return prop_; }
  const Eigen::Vector3d& linVel() const { return linVel_; }
  const Vec& cmd() const { return cmd_; }
  const Vec& criticObs() const { return critic_; }
  const Vec& teacherMap() const { return tmap_; }
  const Vec& metrics() const { return metrics_; }
  const Vec& rewards() const { return rewards_; }
  Vec state() const { return robot_->getGeneralizedCoordinate().e(); }
  Vec velocity() const { return robot_->getGeneralizedVelocity().e(); }
  Vec nominal() const { return q0_; }
  Vec appliedTorque() const { return tau_.tail(kNumJoints); }
  double heightAt(double x, double y) const { return terrain_.heightAt(x, y); }
  bool lidarEnabled() const { return bool(rays_); }

  void setState(const Vec& q, const Vec& v) {
    robot_->setState(q, v);
    updateKinematics();
    updateObservation();
  }

  Eigen::MatrixXd surfaces() const {
    const auto& s = terrain_.surfaces();
    Eigen::MatrixXd out(s.size(), 5);
    for (size_t i = 0; i < s.size(); ++i) out.row(i) << s[i].xmin, s[i].xmax, s[i].ymin, s[i].ymax, s[i].top;
    return out;
  }

  Eigen::Vector4d basePose() const { return {pos_.x(), pos_.y(), pos_.z(), yaw_}; }

  // One Mid-360 frame: rays from the shared table (rotating frame index, evenly subsampled),
  // analytical terrain hits, robot-body AABB self-occlusion and 0.5 m minimum range, scattered
  // as max(z_hit - z_lidar) into the lidar-centered, base-yaw grid em[ix * kLidarCols + iy].
  void scanLidar(float* em, float* lidarPose, float* basePose) {
    if (!rays_) throw std::runtime_error("scan_lidar requires enable_lidar: true");
    raisim::Vec<3> lp;
    raisim::Mat<3, 3> lr;
    robot_->getFramePosition(lidarFrameIdx_, lp);
    robot_->getFrameOrientation(lidarFrameIdx_, lr);
    const Eigen::Vector3d o = lp.e();
    const Eigen::Matrix3d R = lr.e();
    const Eigen::Matrix2d toBase = yawRot(-yaw_);
    std::array<Eigen::Vector3d, kNumContacts> lo, hi;
    const auto& com = robot_->getBodyCOM_W();
    for (int i = 0; i < kNumContacts; ++i) {
      const double half = (i == slot::kPelvis || i == slot::kTorso) ? .13 : .06;
      lo[i] = com[slotBody_[i]].e().array() - half;
      hi[i] = com[slotBody_[i]].e().array() + half;
    }
    std::fill(em, em + kLidarCells, kLidarEmpty);
    const auto& rays = *rays_;
    const size_t start = size_t(lidarFrame_++ % int(rays.size() / kLidarPointsPerFrame)) * kLidarPointsPerFrame;
    const int stride = kLidarPointsPerFrame / lidarRays_;
    for (int r = 0; r < lidarRays_; ++r) {
      const Eigen::Vector3d d = R * rays[start + size_t(r) * stride].cast<double>();
      const double t = terrain_.raycast(o, d);
      if (!(t >= kLidarMinRange && t <= kLidarMaxRange)) continue;
      const Eigen::Vector3d inv = d.cwiseInverse();
      bool occluded = false;
      for (int i = 0; i < kNumContacts && !occluded; ++i) {
        const double h = rayBox(o, inv, lo[i], hi[i]);
        occluded = h > 0. && h < t;
      }
      if (occluded) continue;
      const Eigen::Vector3d offset = t * d;  // hit minus lidar origin
      const Eigen::Vector2d local = toBase * offset.head<2>();
      const long ix = std::lround((local.x() - kLidarX0) / kLidarRes), iy = std::lround((local.y() - kLidarY0) / kLidarRes);
      if (ix < 0 || ix >= kLidarRows || iy < 0 || iy >= kLidarCols) continue;
      float& cell = em[ix * kLidarCols + iy];
      cell = std::max(cell, std::clamp(float(offset.z()), kLidarEmpty, kLidarZMax));
    }
    const Eigen::Vector4d lidar(o.x(), o.y(), o.z(), yaw_);
    Eigen::Map<Eigen::Vector4f> lidarOut(lidarPose), baseOut(basePose);
    lidarOut = lidar.cast<float>();
    baseOut = this->basePose().cast<float>();
  }

 private:
  static constexpr double kContactForce = 1.0;      // N, contact detection threshold
  static constexpr double kTrackWindow = 4.0;       // s, position tracking window
  static constexpr double kHeadingWindow = 2.0;     // s, heading tracking window
  static constexpr double kGoalRadius = 0.5;        // m
  static constexpr double kRobotWeight = 400.0;     // N, link_contact_forces threshold (AME-2)
  static constexpr double kNominalFriction = 0.8;

  struct StepStats {
    std::array<double, kNumContacts> fMax{}, fMean{};
    std::array<bool, 2> footContact{}, slip{}, stumble{};
    std::array<bool, 3> selfCol{};  // knee-knee, ankle-ankle, torso-arm
    bool pitContact = false;
    bool leaped = false;
    double hipAcc = 0., bodyAcc = 0., jointReg = 0., torqueExcess = 0.;
    double tdAirScore = 0., footImpact = 0., clearPen = 0., pBio = 0., effNorm = 0.;
    double edgePen = 0.;
  };

  static std::unique_ptr<raisim::World> makeWorld(const std::string& root) {
    std::lock_guard lock(activationMutex());
    setActivationKeyLocked(root);
    return std::make_unique<raisim::World>();
  }

  double uniform(double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng_); }
  double progress() const { return std::clamp(double(globalStep_) / curriculumSteps_, 0., 1.); }

  void validateRobot() {
    auto names = robot_->getMovableJointNames();
    if (names.size() == kNumJoints + 1) names.erase(names.begin());  // floating root
    if (robot_->getDOF() != kGvDim || robot_->getGeneralizedCoordinateDim() != kGcDim || names.size() != kNumJoints)
      throw std::runtime_error("Expected a floating-base G1 with 23 movable joints");
    for (int j = 0; j < kNumJoints; ++j)
      if (names[j] != kJointNames[j])
        throw std::runtime_error("Joint " + std::to_string(j) + " is " + names[j] + ", expected " + std::string(kJointNames[j]));
    const auto& limits = robot_->getJointLimits();
    lower_.resize(kNumJoints);
    upper_.resize(kNumJoints);
    for (int j = 0; j < kNumJoints; ++j) {
      lower_[j] = limits[6 + j][0];
      upper_[j] = limits[6 + j][1];
    }
  }

  // Maps contact slots to RaiSim bodies (fixed-joint links such as head_link live in their
  // parent body) and every collision geometry to its contact slot.
  void resolveBodies() {
    const auto& bodies = robot_->getBodyNames();
    bodySlot_.resize(bodies.size());
    for (size_t b = 0; b < bodies.size(); ++b) bodySlot_[b] = contactSlot(bodies[b]);
    for (int i = 0; i < kNumContacts; ++i) {
      const auto it = std::find(bodies.begin(), bodies.end(), kContactNames[i]);
      if (it != bodies.end()) {
        slotBody_[i] = it - bodies.begin();
        continue;
      }
      const auto& frames = robot_->getFrames();
      const auto frame = std::find_if(frames.begin(), frames.end(), [&](const auto& f) { return f.bodyName == kContactNames[i]; });
      if (frame == frames.end()) throw std::runtime_error("Contact body not found: " + std::string(kContactNames[i]));
      slotBody_[i] = frame->parentId;
    }
    for (auto& col : robot_->getCollisionBodies()) {
      const std::string& name = col.colBody.name;
      const int s = contactSlot(std::string_view(name).substr(0, name.find('/')));
      handleSlot_[col.getCollisionBody()] = s >= 0 ? s : bodySlot_[col.localIdx];
    }
    lidarFrameIdx_ = robot_->getFrameIdxByName("mid360_joint");
  }

  // Slot of this robot's side (own) or the other side of a contact; -1 if not a contact body.
  int slotOf(raisim::Contact& c, bool own) const {
    const auto it = handleSlot_.find(own == c.isObjectA() ? c.getCollisionBodyA() : c.getCollisionBodyB());
    if (it != handleSlot_.end()) return it->second;
    return own ? bodySlot_[c.getlocalBodyIndex()] : -1;
  }

  Eigen::Vector3d bodyPos(int slot) const {
    raisim::Vec<3> p;
    robot_->getBodyPosition(slotBody_[slot], p);
    return p.e();
  }

  Eigen::Vector3d bodyVel(int slot) const {
    raisim::Vec<3> v;
    robot_->getVelocity(slotBody_[slot], v);
    return v.e();
  }

  void randomizeDynamics() {
    const size_t torso = slotBody_[slot::kTorso];
    raisim::VecDyn rotor(kGvDim);
    rotor.setZero();
    for (int j = 0; j < kNumJoints; ++j) {
      const bool r = randomize_;
      kp_[j] = kKp[j] * (r ? uniform(.85, 1.15) : 1.);
      kd_[j] = kKd[j] * (r ? uniform(.85, 1.15) : 1.);
      rotor[6 + j] = kRotor[j] * (r ? uniform(.85, 1.15) : 1.);
    }
    robot_->setRotorInertia(rotor);
    world_->setDefaultMaterial(randomize_ ? uniform(.3, 1.) : kNominalFriction, 0., 0.);
    robot_->getMass()[torso] = torsoMass0_ + (randomize_ ? uniform(-1., 3.) : 0.);
    Eigen::Vector3d com = torsoCom0_;
    if (randomize_) com += Eigen::Vector3d(uniform(-.02, .02), uniform(-.02, .02), uniform(-.04, .04));
    robot_->getBodyCOM_B()[torso] = com;
    robot_->updateMassInfo();
    delay_ = randomize_ && uniform(0., 1.) < .5;
  }

  void push() {
    Vec v = robot_->getGeneralizedVelocity().e();
    v[0] += uniform(-.4, .4);
    v[1] += uniform(-.4, .4);
    robot_->setGeneralizedVelocity(v);
    nextPush_ += uniform(5., 8.);
  }

  void substep(StepStats& st) {
    const Vec q = robot_->getGeneralizedCoordinate().e().tail(kNumJoints);
    const Vec dq = robot_->getGeneralizedVelocity().e().tail(kNumJoints);
    for (int j = 0; j < kNumJoints; ++j) {
      const double pd = kp_[j] * (target_[j] - q[j]) - kd_[j] * dq[j];
      tau_[6 + j] = dcMotorTorque(pd, dq[j], effort_[j], velLimit_[j]);
      const double pj = tau_[6 + j] * dq[j];
      st.pBio += (pj > 0. ? pj : -.25 * pj) / decimation_;
      st.effNorm += std::pow(tau_[6 + j] / effort_[j], 2) / decimation_;
    }
    robot_->setGeneralizedForce(tau_);
    if (randomize_ && assistMaxForce_ > 0. && assistSteps_ > 0. && globalStep_ < assistSteps_) {
      const double fAssist = assistMaxForce_ * (1. - double(globalStep_) / assistSteps_);
      robot_->setExternalForce(slotBody_[slot::kTorso], {0., 0., fAssist});
    }
    for (int k = 0; k < 2; ++k) prevFootVel_[k] = bodyVel(slot::kFoot[k]);
    world_->integrate();

    std::array<Eigen::Vector3d, kNumContacts> force;
    force.fill(Eigen::Vector3d::Zero());
    std::array<double, 2> footSlipSpeed{}, supportZSum{}, supportFz{};
    std::array<int, 2> loadedPoints{};
    for (auto& c : robot_->getContacts()) {
      if (c.skip()) continue;
      const int a = slotOf(c, true);
      if (c.isSelfCollision()) {
        const int b = slotOf(c, false);
        auto pair = [&](int x, int y) { return (a == x && b == y) || (a == y && b == x); };
        st.selfCol[0] |= pair(slot::kKnee[0], slot::kKnee[1]);
        st.selfCol[1] |= pair(slot::kFoot[0], slot::kFoot[1]);
        st.selfCol[2] |= (a == slot::kTorso && b >= slot::kArmBegin) || (b == slot::kTorso && a >= slot::kArmBegin);
        continue;
      }
      st.pitContact |= c.getPosition()[2] < pitZ_;
      if (a < 0 || !c.getImpulsePtr()) continue;
      const auto& impulse = c.getImpulse().e();
      const Eigen::Vector3d fCon = (c.isObjectA() ? 1. : -1.) * (c.getContactFrame().e().transpose() * impulse) / simDt_;
      force[a] += fCon;
      if (a == slot::kFoot[0] || a == slot::kFoot[1]) {
        const int k = a == slot::kFoot[0] ? 0 : 1;
        if (fCon.z() > 0. && fCon.z() > .5 * fCon.norm() && c.getPosition()[2] >= pitZ_) {
          supportZSum[k] += fCon.z() * c.getPosition()[2];
          supportFz[k] += fCon.z();
        }
        if (std::abs(impulse.z()) > kContactForce * simDt_) {
          raisim::Vec<3> v;
          constexpr auto worldFrame = raisim::ArticulatedSystem::WORLD_FRAME;
          robot_->getVelocity(c.getlocalBodyIndex(), worldFrame, c.getPosition(), worldFrame, v);
          footSlipSpeed[k] += (c.getContactFrame().e() * v.e()).head<2>().norm();
          ++loadedPoints[k];
        }
      }
    }
    for (int i = 0; i < kNumContacts; ++i) {
      const double f = force[i].norm();
      st.fMax[i] = std::max(st.fMax[i], f);
      st.fMean[i] += f / decimation_;
    }

    std::array<bool, 2> subContact{};
    for (int k = 0; k < 2; ++k) subContact[k] = force[slot::kFoot[k]].norm() > kContactForce;
    const std::array<bool, 2> touch = {!prevSubContact_[0] && subContact[0], !prevSubContact_[1] && subContact[1]};
    for (int k = 0; k < 2; ++k) {
      const Eigen::Vector3d& f = force[slot::kFoot[k]];
      const bool contact = subContact[k];
      st.footContact[k] |= contact;
      contactTime_[k] = contact ? contactTime_[k] + simDt_ : 0.;
      airTime_[k] = contact ? 0. : airTime_[k] + simDt_;
      st.slip[k] |= contactTime_[k] > .025 && loadedPoints[k] > 0 && footSlipSpeed[k] > .3 * loadedPoints[k];
      st.stumble[k] |= f.head<2>().norm() > 1.1 * f.z() + 1.;
      if (footEdgeCoef_ > 0. && supportFz[k] > kContactForce) {
        static const std::array<Eigen::Vector3d, 8> kSolePts = {{
            {-.05, -.025, -.033}, {-.05, .025, -.033}, {0., -.025, -.033}, {0., .025, -.033},
            {.06, -.025, -.033}, {.06, .025, -.033}, {.12, -.025, -.033}, {.12, .025, -.033}}};
        const int footSlot = slot::kFoot[k];
        raisim::Mat<3, 3> rot;
        raisim::Vec<3> wFoot;
        robot_->getBodyOrientation(slotBody_[footSlot], rot);
        robot_->getAngularVelocity(slotBody_[footSlot], wFoot);
        const Eigen::Vector3d fp = bodyPos(footSlot), vFoot = bodyVel(footSlot);
        const double hSupport = supportZSum[k] / supportFz[k];
        double edgeSum = 0.;
        for (size_t i = 0; i < kSolePts.size(); ++i) {
          const Eigen::Vector3d rOff = rot.e() * kSolePts[i];
          const Eigen::Vector3d pt = fp + rOff;
          const double h = terrain_.heightAt(pt.x(), pt.y());
          const double pen = terrain_.edgePenaltyAt(pt.x(), pt.y(), hSupport, footEdgeMargin_, footEdgeDrop_, h);
          if (pen > 0.) edgeSum += (pen / 8.) * (.5 + std::min((vFoot + wFoot.e().cross(rOff)).norm(), 2.));
        }
        st.edgePen += edgeSum / decimation_;
      }
      if (touch[k]) {
        const Eigen::Vector3d& vp = prevFootVel_[k];
        st.footImpact += std::pow(std::min(0., vp.z()), 2) + .35 * vp.head<2>().squaredNorm();
      }
      if (!contact && airTime_[k] > .06) {
        // ankle_roll_link origin sits ~3.5 cm above the sole: 0.075 m == 4 cm sole clearance,
        // checked at the ankle and at the toe (+0.11 m) / heel (-0.05 m) along the foot x-axis.
        raisim::Mat<3, 3> footRot;
        robot_->getBodyOrientation(slotBody_[slot::kFoot[k]], footRot);
        const Eigen::Vector3d fp = bodyPos(slot::kFoot[k]), ax = footRot.e().col(0);
        double clear = 1e9;
        for (const double off : {0., .11, -.05}) {
          const Eigen::Vector3d pt = fp + off * ax;
          clear = std::min(clear, pt.z() - terrain_.heightAt(pt.x(), pt.y()));
        }
        st.clearPen += std::pow(std::max(.075 - clear, 0.), 2) / decimation_;
      }
      hadSupported_[k] |= contact;
      prevSubContact_[k] = contact;
    }
    st.leaped |= (!subContact[0] && !subContact[1]);
    // Two-phase single-stance swing envelope: dense linear breakout during iters 0..200 (globalStep 0..6400),
    // smoothly morphing over iters 200..400 into a convex u^2 envelope peaking at 0.38-0.44s (~2.0 Hz stride).
    if (subContact[0] != subContact[1]) {
      const int sw = subContact[0] ? 1 : 0, stIdx = 1 - sw;
      const double tAir = airTime_[sw];
      if (tAir > .04 && tAir < .62 && hadSupported_[sw]) {
        const double u = std::clamp((tAir - .04) / std::max(airTimeTarget_, .1), 0., 1.);
        const double peakEnd = .04 + airTimeTarget_ + .06;
        const double linEnv = tAir <= peakEnd ? u : std::max(0., 1. - (tAir - peakEnd) / .18);
        const double quadEnv = tAir <= peakEnd ? (u * u) : std::max(0., 1. - (tAir - peakEnd) / .18);
        const double dz = bodyPos(slot::kFoot[sw]).z() - bodyPos(slot::kFoot[stIdx]).z();
        const double yaw = yawOf(robot_->getBaseOrientation().e());
        const Eigen::Vector2d fwd(std::cos(yaw), std::sin(yaw));
        const double vSw = fwd.dot(bodyVel(slot::kFoot[sw]).head<2>());
        const double swingEarly = .40 * linEnv + .30 * std::clamp(dz / .10, 0., 1.) + .30 * std::clamp(vSw / 1.2, 0., 1.);
        const double swingLong = quadEnv * (.50 + .25 * std::clamp(dz / .12, 0., 1.) + .25 * std::clamp(vSw / 1.0, 0., 1.));
        const double phase = std::clamp((double(globalStep_) - 6400.) / 6400., 0., 1.);
        st.tdAirScore += ((1. - phase) * swingEarly + phase * swingLong) / decimation_;
      }
    }
  }

  // Centroidal angular momentum (world frame) about the composite CoM.
  Eigen::Vector3d centroidalAngularMomentum() const {
    const auto& mass = robot_->getMass();
    const auto& com = robot_->getBodyCOM_W();
    const auto& inertia = robot_->getInertia();
    const size_t n = mass.size();
    std::vector<Eigen::Vector3d> vCom(n);
    double mTot = 0.;
    Eigen::Vector3d pc = Eigen::Vector3d::Zero(), vc = Eigen::Vector3d::Zero();
    for (size_t b = 0; b < n; ++b) {
      raisim::Vec<3> origin, v, w;
      robot_->getBodyPosition(b, origin);
      robot_->getVelocity(b, v);
      robot_->getAngularVelocity(b, w);
      vCom[b] = v.e() + w.e().cross(com[b].e() - origin.e());
      mTot += mass[b];
      pc += mass[b] * com[b].e();
      vc += mass[b] * vCom[b];
    }
    pc /= mTot;
    vc /= mTot;
    Eigen::Vector3d L = Eigen::Vector3d::Zero();
    for (size_t b = 0; b < n; ++b) {
      raisim::Mat<3, 3> R;
      raisim::Vec<3> w;
      robot_->getBodyOrientation(b, R);
      robot_->getAngularVelocity(b, w);
      L += (com[b].e() - pc).cross(mass[b] * (vCom[b] - vc)) + R.e() * inertia[b].e() * R.e().transpose() * w.e();
    }
    return L;
  }

  void updateKinematics() {
    const auto& gc = robot_->getGeneralizedCoordinate();
    const auto& gv = robot_->getGeneralizedVelocity();
    raisim::Mat<3, 3> rot;
    robot_->getBaseOrientation(rot);
    R_ = rot.e();
    pos_ = gc.e().head<3>();
    gravity_ = -R_.row(2).transpose();
    linVel_ = R_.transpose() * gv.e().head<3>();
    omega_ = R_.transpose() * gv.e().segment<3>(3);
    yaw_ = yawOf(R_);
  }

  Eigen::Vector2d goalDelta() const { return Eigen::Vector2d(goal_.x, goal_.y) - pos_.head<2>(); }
  double headingError() const { return wrapAngle(goal_.yaw - yaw_); }
  double timeLeft() const { return episodeSeconds_ - elapsed_; }

  void checkTermination(const StepStats& st) {
    const double dist = goalDelta().norm();
    term_[kGravity] = elapsed_ > .2 && (std::abs(gravity_.x()) > .985 || std::abs(gravity_.y()) > .7 || gravity_.z() > 0.);
    term_[kHipAcc] = elapsed_ > 1. && st.hipAcc > 100.;
    term_[kIllegalContact] = elapsed_ > 1. && std::max(st.fMean[slot::kPelvis], st.fMean[slot::kTorso]) > 400.;
    term_[kPit] = pos_.z() < pitZ_ || st.pitContact;
    term_[kStagnation] = false;
    if (elapsed_ >= stagnationT_ + 5. - 1e-9) {
      term_[kStagnation] = dist > 1. && (pos_.head<2>() - anchor_).norm() < .5;
      anchor_ = pos_.head<2>();
      stagnationT_ += 5.;
    }
    term_[kNonFinite] = !robot_->getGeneralizedCoordinate().e().allFinite() || !robot_->getGeneralizedVelocity().e().allFinite();
    terminated_ = std::find(term_.begin(), term_.end(), true) != term_.end();
  }

  void computeRewards(const StepStats& st) {
    Eigen::Matrix<double, kNumRewards, 1> r = Eigen::Matrix<double, kNumRewards, 1>::Zero();
    if (!term_[kNonFinite]) {
      const Vec q = robot_->getGeneralizedCoordinate().e().tail(kNumJoints);
      const Vec dq = robot_->getGeneralizedVelocity().e().tail(kNumJoints);
      const Eigen::Vector3d vTorsoW = bodyVel(slot::kTorso);
      const Eigen::Vector2d delta = goalDelta();
      const double dist = delta.norm(), psi = headingError();
      const double posMask = (timeLeft() < kTrackWindow) / kTrackWindow;
      const double headMask = (timeLeft() < kHeadingWindow) / kHeadingWindow;
      const bool atGoal = dist < kGoalRadius;
      const double polishFrac = polishEndSteps_ > polishStartSteps_
          ? std::clamp((double(globalStep_) - polishStartSteps_) / (polishEndSteps_ - polishStartSteps_), 0., 1.) : 1.;
      const double polishScale = polishInitScale_ + (1. - polishInitScale_) * polishFrac;
      const double obsFrac = std::clamp((scanRange_ - obsScanLow_) / .19, 0., 1.);
      const double bioScale = polishScale * (1. - (1. - obsBiomechFloor_) * obsFrac);
      const double headScale = polishScale * (1. - .5 * (1. - obsBiomechFloor_) * obsFrac);
      r[kPositionTracking] = posMask / (1. + (dist * .5) * (dist * .5));
      r[kHeadingTracking] = atGoal ? headMask / (1. + psi * psi) : 0.;
      const double vxy = vTorsoW.head<2>().norm();
      const double vProj = vTorsoW.head<2>().dot(delta) / (dist + 1e-6);
      const Eigen::Vector2d fwd(std::cos(yaw_), std::sin(yaw_));
      const double align = std::clamp((fwd.dot(delta) / (dist + 1e-6) + .5) / 1.5, .2, 1.);
      const double vmaxEff = move2goalObsVmax_ > move2goalVmax_
          ? move2goalVmax_ + (move2goalObsVmax_ - move2goalVmax_) * obsFrac : move2goalVmax_;
      const double brakeDist = std::max(1.5, vmaxEff / .75);
      const double vCap = dist < brakeDist ? std::clamp(.75 * dist, std::min(.25, vmaxEff), vmaxEff) : vmaxEff;
      const double vClamped = std::clamp(vProj, 0., vCap);
      double speedScore = vClamped <= .35 ? .50 * (vClamped / .35)
                                          : .50 + .50 * ((vClamped - .35) / std::max(vCap - .35, .1));
      // Overspeed near the goal decays smoothly so braking beats arriving at full speed.
      if (dist < brakeDist && vProj > vCap) speedScore *= std::exp(-2. * (vProj - vCap));
      const double m2gScale = 1. + (move2goalPolishScale_ - 1.) * polishFrac;
      const double overspeedLimit = vmaxEff > move2goalVmax_ ? std::max(1.8, vCap + .4) : 1.8;
      r[kMove2Goal] = (atGoal ? 1. : (vxy <= overspeedLimit ? speedScore * align : 0.)) * m2gScale;
      if (obsM2gGain_ > 0.) r[kMove2Goal] *= 1. + obsM2gGain_ * obsFrac;
      if (atGoal && std::abs(psi) < .5) {
        const double dFoot = .5 * ((contactState_[slot::kFoot[0]] < .5) + (contactState_[slot::kFoot[1]] < .5));
        const double dG = 1. - gravity_.z() * gravity_.z();
        const double dQ = (q - q0_.tail(kNumJoints)).cwiseAbs().mean();
        r[kStandAtGoal] = std::exp(-(dFoot + dG + dQ + dist) / 4.);
      }
      r[kSpinning] = std::abs(omega_.z()) > 3. ? 1. : 0.;
      r[kLeaping] = (elapsed_ >= .2 && st.leaped && scanRange_ < .3) ? 1. : 0.;
      for (int i = 0; i < kNumContacts; ++i) {
        if (i != slot::kFoot[0] && i != slot::kFoot[1]) r[kNonFootContacts] += contactState_[i];
        const double fClamp = std::min(st.fMean[i], 2. * kRobotWeight);
        const double fViol = std::max(fClamp - kRobotWeight, 0.);
        r[kLinkContactForces] += fViol * fViol;
      }
      r[kStumbling] = st.stumble[0] + st.stumble[1] + footEdgeCoef_ * st.edgePen;
      r[kSlippage] = st.slip[0] + st.slip[1];
      r[kSelfCol] = st.selfCol[0] + st.selfCol[1] + st.selfCol[2];
      raisim::Mat<3, 3> torsoRot;
      raisim::Vec<3> torsoAngW;
      robot_->getBodyOrientation(slotBody_[slot::kTorso], torsoRot);
      robot_->getAngularVelocity(slotBody_[slot::kTorso], torsoAngW);
      const double torsoRollRate = torsoRot.e().col(0).dot(torsoAngW.e());
      r[kBaseRollRate] = torsoRollRate * torsoRollRate;
      const Eigen::Vector3d wT = torsoRot.e().transpose() * torsoAngW.e();
      const Eigen::Vector3d gT = -torsoRot.e().row(2).transpose();
      r[kHeadStab] = (wT.x() * wT.x() + wT.y() * wT.y() + .5 * wT.z() * wT.z()
                      + 4. * (gT.x() * gT.x() + gT.y() * gT.y())) * headScale;
      Eigen::Vector3d lYaw = centroidalAngularMomentum();
      lYaw.head<2>() = yawRot(-yaw_) * lYaw.head<2>();
      r[kWbam] = (lYaw.x() * lYaw.x() + lYaw.y() * lYaw.y() + 2. * lYaw.z() * lYaw.z()) * bioScale;
      r[kJointReg] = st.jointReg;
      r[kActionSmooth] = (action_ - prevAction_).squaredNorm()
          + actionJerkCoef_ * bioScale * (action_ - 2. * prevAction_ + prevPrevAction_).squaredNorm();
      r[kBodyLinAcc] = st.bodyAcc;
      for (int j = 0; j < kNumJoints; ++j) {
        r[kJointPosLimits] += std::max(q[j] - .95 * upper_[j], 0.) + std::max(.95 * lower_[j] - q[j], 0.);
        r[kJointVelLimits] += std::max(std::abs(dq[j]) - .9 * velLimit_[j], 0.);
      }
      r[kMetabolicPower] = (.004 * st.pBio + .15 * st.effNorm) * bioScale;
      const double upperScale = scanRange_ < .3 ? 1. : .1;
      auto dq0 = [&](int j) { return std::pow(q[j] - q0_[7 + j], 2); };
      if (!freeArmSwing_) {
        for (int j = 15; j < kNumJoints; ++j) r[kUpperShaping] += dq0(j) * upperScale;
      } else {
        const double pitchScale = obsWaistPitchRelax_ ? 1. - .9 * obsFrac : 1.;
        r[kUpperShaping] += .05 * dq0(12) + 1.5 * (dq0(13) + dq0(14) * pitchScale);
        for (const int s : {15, 19}) {
          const double elbow = q[s + 3];
          r[kUpperShaping] += (.05 * dq0(s) + dq0(s + 1) + dq0(s + 2) + .1 * dq0(s + 3)) * upperScale
              + 2. * (std::pow(std::max(.25 - elbow, 0.), 2) + std::pow(std::max(elbow - 1.05, 0.), 2));
        }
      }
      r[kJointTorqueLimits] = st.torqueExcess;
      const double footYawScale = .1 + .9 * (std::abs(linVel_.x()) > .3);
      for (int k = 0; k < 2; ++k) {
        raisim::Mat<3, 3> foot;
        robot_->getBodyOrientation(slotBody_[slot::kFoot[k]], foot);
        r[kFootYaw] += std::pow(wrapAngle(yawOf(foot.e()) - yaw_), 2) * footYawScale;
      }
      const double airAnneal = airTimeAnnealSteps_ > 0.
          ? std::clamp(1. - double(globalStep_) / airTimeAnnealSteps_, 0., 1.) : 1.;
      if (airAnneal > 0. && elapsed_ > .3 && dist >= .75)
        r[kFeetAirTime] = st.tdAirScore * std::clamp(vProj / .25, 0., 1.) * airAnneal;
      const double moveGate = (elapsed_ > .3 && dist >= .75 && vProj > .25) ? 1. : 0.;
      const double impact = st.footImpact / controlDt_;
      double clearance = 2. * st.clearPen * moveGate;
      if (kneeShapeCoef_ > 0.) {
        const double kneeHyper = std::pow(std::max(.05 - q[3], 0.), 2) + std::pow(std::max(.05 - q[9], 0.), 2);
        clearance += kneeShapeCoef_ * (200. * kneeHyper);
      }
      // Keep uniform scaling rounding when the scales match. Only touchdown impact relaxes on obstacles.
      r[kFootImpact] = bioScale == polishScale ? (impact + clearance) * polishScale
                                               : impact * bioScale + clearance * polishScale;
    }
    r[kEarlyTermination] = terminated_;
    for (int i = 0; i < kNumRewards; ++i) rewards_[i] = weights_[i] * r[i] * controlDt_;
  }

  void updateObservation() {
    const Vec gc = robot_->getGeneralizedCoordinate().e(), gv = robot_->getGeneralizedVelocity().e();
    prop_ << omega_, gravity_, gc.tail(kNumJoints) - q0_.tail(kNumJoints), gv.tail(kNumJoints), action_;
    const Eigen::Vector2d d = yawRot(-yaw_) * goalDelta();
    const double psi = headingError();
    cmdRaw_ << d, std::sin(psi), std::cos(psi);
    cmd_ = cmdRaw_;
    const double dNorm = d.norm();
    if (dNorm > 2.) {
      cmd_.head<2>() *= 2. / dNorm;
      if (randomize_) {
        const double randYaw = uniform(-kPi, kPi);
        cmd_[2] = std::sin(randYaw);
        cmd_[3] = std::cos(randYaw);
      }
    }
    const Eigen::Matrix2d toWorld = yawRot(yaw_);
    Vec scan(kMapCells);
    const bool driftTeacher = tmapDrift_.squaredNorm() > 0.;
    double hMin = 1e9, hMax = -1e9;
    for (int ix = 0; ix < kMapRows; ++ix)
      for (int iy = 0; iy < kMapCols; ++iy) {
        const int c = ix * kMapCols + iy;
        const Eigen::Vector2d local(kMapX0 + ix * kMapRes, kMapY0 + iy * kMapRes);
        const Eigen::Vector2d w = pos_.head<2>() + toWorld * local;
        const double h = terrain_.heightAt(w.x(), w.y());
        hMin = std::min(hMin, h);
        hMax = std::max(hMax, h);
        const double z = std::clamp(h - pos_.z() + kMapZOffset, -kMapZClip, kMapZClip);
        scan[c] = z;
        double zT = z;
        if (driftTeacher) {
          const double hT = terrain_.heightAt(w.x() + tmapDrift_.x(), w.y() + tmapDrift_.y());
          zT = std::clamp(hT - pos_.z() + kMapZOffset, -kMapZClip, kMapZClip);
        }
        tmap_.segment<3>(3 * c) << local, zT;
      }
    scanRange_ = hMax - hMin;
    critic_ << linVel_, prop_, cmdRaw_, timeLeft() / episodeSeconds_, contactState_, scan;
  }

  void finishEpisode() {
    const double dist = goalDelta().norm();
    success_ = !terminated_ && dist < kGoalRadius && timeLeft() < 4.;
    if (!standGoal_) {
      double& ema = emas_[kind_];
      ema = .5 * ema + .5 * success_;
      if (curriculum_ && fixedLevel_ < 0) {
        if (success_ && ema > .55) levels_[kind_] = std::min(levels_[kind_] + 1, 9);
        else if (!success_ && (terminated_ || dist > 2.0) && ema < .25)
          levels_[kind_] = std::max(levels_[kind_] - 1, minInitLevel_);
      }
    }
  }

  void writeMetrics() {
    const double speed = robot_->getGeneralizedVelocity().e().head<2>().norm();
    metrics_ << kind_, episodeLevel_, goalDelta().norm(), std::abs(headingError()), elapsed_, success_, emas_[kind_],
        timeout() && !terminated_, term_[kGravity], term_[kHipAcc], term_[kIllegalContact], term_[kPit],
        term_[kStagnation], term_[kNonFinite], speed;
  }

  // Simulation and robot model
  std::unique_ptr<raisim::World> world_;
  Terrain terrain_;
  raisim::ArticulatedSystem* robot_ = nullptr;
  std::array<size_t, kNumContacts> slotBody_{};
  std::vector<int> bodySlot_;
  std::unordered_map<const void*, int> handleSlot_;
  size_t lidarFrameIdx_ = 0;
  std::shared_ptr<const RayTable> rays_;
  Vec q0_, lower_, upper_;
  double torsoMass0_ = 0.;
  Eigen::Vector3d torsoCom0_;

  // Configuration
  double simDt_, controlDt_, episodeSeconds_, actionScale_, actionClip_, curriculumSteps_, airTimeAnnealSteps_, standProb_;
  double assistMaxForce_, assistSteps_, airTimeTarget_, move2goalVmax_, move2goalPolishScale_, actionJerkCoef_;
  double polishInitScale_, polishStartSteps_, polishEndSteps_, baseZ0_;
  double obsBiomechFloor_, move2goalObsVmax_;
  double obsScanLow_, footEdgeCoef_, footEdgeMargin_, footEdgeDrop_, tmapDriftXy_, kneeShapeCoef_;
  JointArray effort_ = kEffort, velLimit_ = kVelLimit;
  double obsM2gGain_;
  int decimation_, minInitLevel_, maxInitLevel_, fixedKind_, fixedLevel_, lidarRays_;
  bool curriculum_, randomize_, freeArmSwing_, obsWaistPitchRelax_;
  std::array<double, kNumKinds> terrainProbs_;
  std::array<double, kNumRewards> weights_;

  // Episode state
  std::mt19937 rng_, driftRng_;
  JointArray kp_{}, kd_{};
  bool delay_ = false, terminated_ = false, success_ = false;
  std::array<int, kNumKinds> levels_{};
  std::array<double, kNumKinds> emas_{};
  bool standGoal_ = false;
  int kind_ = 0, episodeLevel_ = 0, lidarFrame_ = 0, accBlankSteps_ = 0;
  std::int64_t globalStep_ = 0;
  double elapsed_ = 0., pitZ_ = 0., nextPush_ = 0., stagnationT_ = 0.;
  Goal goal_{};
  Eigen::Vector2d anchor_;
  Eigen::Vector2d tmapDrift_ = Eigen::Vector2d::Zero();
  std::array<bool, kNumTerminations> term_{};
  std::array<double, 2> contactTime_{}, airTime_{};
  std::array<bool, 2> prevSubContact_{}, hadSupported_{};
  std::array<Eigen::Vector3d, 2> prevFootVel_;
  int lastTouchdownFoot_ = -1;
  std::array<Eigen::Vector3d, kNumContacts> prevBodyPos_, prevBodyVel_;
  Vec action_, prevAction_, prevPrevAction_, target_, tau_, prevDq_;

  // Kinematics and outputs
  Eigen::Matrix3d R_;
  Eigen::Vector3d pos_, gravity_, linVel_, omega_;
  double yaw_ = 0., scanRange_ = 0.;
  Vec rewards_, metrics_, contactState_, prop_, cmd_, cmdRaw_, critic_, tmap_;
};

}  // namespace loco
