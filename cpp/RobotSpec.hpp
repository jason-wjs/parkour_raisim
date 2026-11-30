#pragma once
// Single source of truth for the 23-DoF G1 (assets/g1/g1_sparse.urdf) and the
// observation / reward contracts shared by the RaiSim backend and Python.
#include <algorithm>
#include <array>
#include <string_view>

namespace loco {

inline constexpr int kNumJoints = 23;
inline constexpr int kGcDim = 7 + kNumJoints;  // pos(3) quat(4, wxyz) joints
inline constexpr int kGvDim = 6 + kNumJoints;  // lin(3) ang(3) joints, world frame

// prop = [ang_vel_b(3), gravity_b(3), q - q0(23), dq(23), last_action(23)]
inline constexpr int kPropDim = 3 + 3 + 3 * kNumJoints;
inline constexpr int kLinVelDim = 3;
inline constexpr int kCmdDim = 4;       // [dx_b, dy_b, sin(dyaw), cos(dyaw)]
inline constexpr int kNumContacts = 24;

// Yaw-aligned height scan around the base: x (rows) in [-0.5, 1.5], y (cols) in [-0.56, 0.56].
inline constexpr int kMapRows = 26, kMapCols = 15, kMapCells = kMapRows * kMapCols;
inline constexpr double kMapX0 = -0.5, kMapY0 = -0.56, kMapRes = 0.08;
inline constexpr int kTeacherMapDim = 3 * kMapCells;  // [local_x, local_y, z] per cell
inline constexpr double kMapZOffset = 0.74, kMapZClip = 1.5;

// critic = [lin_vel(3), prop(75), cmd_raw(4), time_left(1), contacts(24), flat_scan(390)]
inline constexpr int kCriticDim = kLinVelDim + kPropDim + kCmdDim + 1 + kNumContacts + kMapCells;
static_assert(kPropDim == 75 && kMapCells == 390 && kCriticDim == 497);

// Lidar-centered elevation map with base-yaw axes: x in [-3, 3], y in [-1.5, 1.5].
inline constexpr int kLidarRows = 201, kLidarCols = 101, kLidarCells = kLidarRows * kLidarCols;
inline constexpr double kLidarX0 = -3.0, kLidarY0 = -1.5, kLidarRes = 0.03;
inline constexpr float kLidarEmpty = -3.f, kLidarZMax = 2.f;
inline constexpr int kLidarPointsPerFrame = 20000;  // Mid-360: 200k pts/s at 10 Hz
inline constexpr double kLidarMinRange = 0.5, kLidarMaxRange = 40.0;

inline constexpr double kBaseZ0 = 0.78;

// Canonical order == movable joints of g1_sparse.urdf (validated at runtime).
inline constexpr std::array<std::string_view, kNumJoints> kJointNames = {
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint"};

using JointArray = std::array<double, kNumJoints>;
inline constexpr JointArray kQ0 = {-0.30, 0, 0, 0.62, -0.33, 0, -0.30, 0, 0, 0.62, -0.33, 0,
                                   0, 0, 0, 0.35, 0.16, 0, 0.30, 0.35, -0.16, 0, 0.30};
inline constexpr JointArray kKp = {88, 139, 88, 139, 35, 35, 88, 139, 88, 139, 35, 35,
                                   88, 50, 50, 35, 40, 40, 40, 35, 40, 40, 40};
inline constexpr JointArray kKd = {2, 3, 2, 3, 0.8, 0.8, 2, 3, 2, 3, 0.8, 0.8,
                                   2, 1, 1, 0.8, 1, 1, 1, 0.8, 1, 1, 1};
inline constexpr JointArray kEffort = {88, 139, 88, 139, 35, 35, 88, 139, 88, 139, 35, 35,
                                       88, 35, 35, 25, 25, 25, 25, 25, 25, 25, 25};
inline constexpr JointArray kVelLimit = {32, 20, 32, 20, 30, 30, 32, 20, 32, 20, 30, 30,
                                         32, 30, 30, 37, 37, 37, 37, 37, 37, 37, 37};
inline constexpr JointArray kRotor = {
    0.01017752004, 0.025101925, 0.01017752004, 0.025101925, 0.00721945, 0.00721945,
    0.01017752004, 0.025101925, 0.01017752004, 0.025101925, 0.00721945, 0.00721945,
    0.01017752004, 0.00721945, 0.00721945,
    0.003609725, 0.003609725, 0.003609725, 0.003597,
    0.003609725, 0.003609725, 0.003609725, 0.003597};
inline constexpr int kUpperBegin = 12;  // waist + arms: joints 12..22

// DC-motor torque-speed envelope applied to the PD torque.
inline double dcMotorTorque(double tauPd, double dq, double effort, double velLimit) {
  const double sat = 1.25 * effort, ratio = dq / velLimit;
  const double maxT = std::clamp(sat * (1. - ratio), 0., effort);
  const double minT = std::clamp(-sat * (1. + ratio), -effort, 0.);
  return std::clamp(tauPd, minT, maxT);
}

inline double dcMotorTorque(int j, double tauPd, double dq) {
  return dcMotorTorque(tauPd, dq, kEffort[j], kVelLimit[j]);
}

inline constexpr std::array<std::string_view, kNumContacts> kContactNames = {
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "left_hip_roll_link", "right_hip_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "left_knee_link", "right_knee_link",
    "left_ankle_roll_link", "right_ankle_roll_link", "waist_yaw_link", "torso_link", "head_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link", "right_elbow_link",
    "left_rubber_hand", "right_rubber_hand"};
namespace slot {
inline constexpr int kPelvis = 0, kHipPitch[2] = {1, 2}, kKnee[2] = {7, 8}, kFoot[2] = {9, 10};
inline constexpr int kTorso = 12, kArmBegin = 16;  // shoulder_roll .. hands (non-adjacent to torso)
}  // namespace slot

// URDF links that carry collision geometry but are not contact slots.
inline constexpr std::array<std::pair<std::string_view, std::string_view>, 11> kContactAliases = {{
    {"pelvis_contour_link", "pelvis"}, {"waist_roll_link", "waist_yaw_link"}, {"logo_link", "torso_link"},
    {"left_ankle_pitch_link", "left_ankle_roll_link"}, {"right_ankle_pitch_link", "right_ankle_roll_link"},
    {"left_wrist_roll_link", "left_rubber_hand"}, {"left_wrist_pitch_link", "left_rubber_hand"},
    {"left_wrist_yaw_link", "left_rubber_hand"}, {"right_wrist_roll_link", "right_rubber_hand"},
    {"right_wrist_pitch_link", "right_rubber_hand"}, {"right_wrist_yaw_link", "right_rubber_hand"}}};

inline int contactSlot(std::string_view link) {
  for (const auto& [from, to] : kContactAliases)
    if (link == from) link = to;
  for (int i = 0; i < kNumContacts; ++i)
    if (kContactNames[i] == link) return i;
  return -1;
}

inline constexpr int kNumRewards = 26;
inline constexpr std::array<std::string_view, kNumRewards> kRewardNames = {
    "position_tracking", "heading_tracking", "move2goal", "standatgoal", "early_termination",
    "undesired_spinning", "undesired_leaping", "undesired_non_foot_contacts", "undesired_stumbling",
    "undesired_slippage", "undesired_self_col", "base_roll_rate", "joint_regularization",
    "action_smoothness", "link_contact_forces", "body_lin_acc", "joint_pos_limits", "joint_vel_limits",
    "joint_torque_limits", "uppershaping", "foot_yaw", "feet_air_time",
    "wbam", "head_stab", "metabolic_power", "foot_impact"};
enum Reward {
  kPositionTracking, kHeadingTracking, kMove2Goal, kStandAtGoal, kEarlyTermination,
  kSpinning, kLeaping, kNonFootContacts, kStumbling, kSlippage, kSelfCol, kBaseRollRate,
  kJointReg, kActionSmooth, kLinkContactForces, kBodyLinAcc, kJointPosLimits, kJointVelLimits,
  kJointTorqueLimits, kUpperShaping, kFootYaw, kFeetAirTime,
  kWbam, kHeadStab, kMetabolicPower, kFootImpact
};

inline constexpr int kNumMetrics = 15;
inline constexpr std::array<std::string_view, kNumMetrics> kMetricNames = {
    "kind", "level", "dist_to_goal", "heading_error", "elapsed", "success", "success_ema", "timeout",
    "term_gravity", "term_hip_acc", "term_illegal_contact", "term_pit", "term_stagnation", "term_non_finite",
    "speed_xy"};

}  // namespace loco
