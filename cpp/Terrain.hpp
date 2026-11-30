#pragma once
// Static box terrain. Every solid is the analytical box
// [xmin, xmax] x [ymin, ymax] x [kFloor, top], so a Surface row fully
// reconstructs the collision geometry (e.g. in MuJoCo).
#include <raisim/World.hpp>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

namespace loco {

inline constexpr double kInf = std::numeric_limits<double>::infinity();
inline constexpr double kPi = std::numbers::pi;
inline double wrapAngle(double a) { return std::remainder(a, 2. * kPi); }

struct Surface {
  double xmin, xmax, ymin, ymax, top;
  bool contains(double x, double y, double margin = 0.) const {
    return x >= xmin + margin && x <= xmax - margin && y >= ymin + margin && y <= ymax - margin;
  }
  // Goal-safety margin: 0.25 m, reduced on small stones.
  double inset() const { return std::min(0.25, 0.25 * std::min(xmax - xmin, ymax - ymin)); }
};

struct Goal { double x, y, z, yaw; };

// Entry distance of the ray o + t d (inv = 1 / d) into the AABB [lo, hi]; negative when o is
// inside, +inf on a miss.
inline double rayBox(const Eigen::Vector3d& o, const Eigen::Vector3d& inv,
                     const Eigen::Vector3d& lo, const Eigen::Vector3d& hi) {
  const Eigen::Vector3d a = (lo - o).cwiseProduct(inv), b = (hi - o).cwiseProduct(inv);
  const double tin = a.cwiseMin(b).maxCoeff(), tout = a.cwiseMax(b).minCoeff();
  return tout >= std::max(tin, 0.) ? tin : kInf;
}

enum TerrainKind : int {
  kFlat, kRough, kStairsUp, kStairsDown, kGaps, kStones, kBoxes, kClimbUp, kClimbDown, kNumKinds
};

class Terrain {
 public:
  static constexpr double kFloor = -1.5;  // pit floor (ground plane)
  static constexpr double kHalf = 1.5;    // start platform half size and course half width

  explicit Terrain(raisim::World& world) : world_(world) { world_.addGround(kFloor); }
  Terrain(const Terrain&) = delete;
  Terrain& operator=(const Terrain&) = delete;

  // Rebuilds the layout. Boxes are removed and recreated (RaiSim boxes cannot be resized),
  // so the world holds exactly the current boxes after every reset.
  void build(int kind, int level, std::mt19937& rng) {
    if (kind < 0 || kind >= kNumKinds || level < 0 || level > 9)
      throw std::invalid_argument("terrain kind must be 0..8 and level 0..9");
    for (auto* box : boxes_) world_.removeObject(box);
    boxes_.clear();
    surfaces_.clear();
    kind_ = kind;
    const double d = level / 9.;
    auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    switch (kind) {
      case kFlat:
        add(-7., 7., -7., 7., 0.);
        break;
      case kRough: {  // 48 one-metre tiles around the platform + 4 outer aprons
        const double amp = .01 + .04 * d;
        platform(0.);
        constexpr std::array<double, 8> e = {-4.5, -3.5, -2.5, -1.5, 1.5, 2.5, 3.5, 4.5};
        for (int i = 0; i < 7; ++i)
          for (int j = 0; j < 7; ++j)
            if (i != 3 || j != 3) add(e[i], e[i + 1], e[j], e[j + 1], uniform(-amp, amp));
        add(4.5, 7., -7., 7., uniform(-amp, amp));
        add(-7., -4.5, -7., 7., uniform(-amp, amp));
        add(-4.5, 4.5, 4.5, 7., uniform(-amp, amp));
        add(-4.5, 4.5, -7., -4.5, uniform(-amp, amp));
        break;
      }
      case kStairsUp:
      case kStairsDown: {  // n risers of height h, last tread continues as a 4 m landing
        const int n = std::uniform_int_distribution<int>(8, 10)(rng);
        const double h = .04 + .14 * d, depth = uniform(.30, .38);
        const double sign = kind == kStairsUp ? 1. : -1., start = kind == kStairsUp ? 0. : n * h;
        platform(start);
        double x = kHalf;
        for (int i = 1; i < n; ++i, x += depth) add(x, x + depth, -kHalf, kHalf, start + sign * i * h);
        add(x, x + 4., -kHalf, kHalf, start + sign * n * h);
        break;
      }
      case kGaps: {  // two clean jumpable gaps (0.14..0.70 m) with recovery & far landings
        const double gap = .14 + .56 * d;
        const double midLen = uniform(1.4, 1.8);
        platform(0.);
        const double x1 = kHalf + gap;
        add(x1, x1 + midLen, -kHalf, kHalf, 0.);
        const double x2 = x1 + midLen + gap;
        add(x2, x2 + 4., -kHalf, kHalf, 0.);
        break;
      }
      case kStones: {  // three aligned rows with mild jitter (no center pit)
        const double size = .65 - .24 * d, gap = .06 + .08 * d, pitch = size + gap, var = .04 * d;
        platform(0.);
        double end = kHalf;
        for (double x0 = kHalf + gap; x0 + size <= 6.2; x0 += pitch)
          for (int row = -1; row <= 1; ++row) {
            const double x = x0 + uniform(-.25 * gap, .25 * gap);
            const double y = row * pitch + uniform(-.25 * gap, .25 * gap);
            add(x, x + size, y - .5 * size, y + .5 * size, uniform(-var, var));
            end = std::max(end, x + size);
          }
        add(end + gap, end + gap + 3.5, -kHalf, kHalf, 0.);
        break;
      }
      case kBoxes: {  // 10 x 5 grid of flat and raised blocks
        const double h = .04 + .22 * d, dx = .55, dy = .6;
        platform(0.);
        for (int i = 0; i < 10; ++i)
          for (int j = 0; j < 5; ++j)
            add(kHalf + i * dx, kHalf + (i + 1) * dx, -kHalf + j * dy, -kHalf + (j + 1) * dy,
                uniform(0., h));
        add(kHalf + 10 * dx, kHalf + 10 * dx + 3., -kHalf, kHalf, 0.);
        break;
      }
      case kClimbUp: {  // runway [-1.5, 2.0] -> raised ledge [2.0, 7.5] at h = 0.08..0.48 m
        const double h = .08 + .40 * d;
        add(-kHalf, 2., -kHalf, kHalf, 0.);
        add(2., 7.5, -kHalf, kHalf, h);
        break;
      }
      case kClimbDown: {  // elevated runway [-1.5, 2.0] -> lower landing [2.0, 7.5], drop 0.10..0.55 m
        const double h = .10 + .45 * d;
        add(-kHalf, 2., -kHalf, kHalf, h);
        add(2., 7.5, -kHalf, kHalf, 0.);
        break;
      }
    }
    createBoxes();
  }

  double heightAt(double x, double y) const {
    double h = kFloor;
    for (const auto& s : surfaces_)
      if (s.contains(x, y)) h = std::max(h, s.top);
    return h;
  }

  double edgePenaltyAt(double x, double y, double hSupport, double margin, double dropThresh,
                       double h) const {
    if (!(margin > 0.) || !(dropThresh > 0.) || !std::isfinite(x) || !std::isfinite(y) ||
        !std::isfinite(hSupport) || !std::isfinite(h))
      return 0.;
    if (h < hSupport - dropThresh) {
      double dOut = margin;
      for (const auto& s : surfaces_) {
        if (s.top < hSupport - dropThresh) continue;
        dOut = std::min(dOut, std::hypot(x - std::clamp(x, s.xmin, s.xmax),
                                         y - std::clamp(y, s.ymin, s.ymax)));
      }
      return 1. + std::clamp(dOut / margin, 0., 1.);
    }
    constexpr double eps = 1e-3;
    double bestClear = -1.;
    for (const auto& s : surfaces_) {
      if (!s.contains(x, y) || s.top < h - 1e-6) continue;
      double dDrop = margin;
      auto check = [&](double distance, double outsideX, double outsideY) {
        if (distance < dDrop && heightAt(outsideX, outsideY) < h - dropThresh) dDrop = distance;
      };
      for (double ex : {s.xmin, s.xmax}) {
        const double ox = ex + (ex == s.xmin ? -eps : eps);
        check(std::abs(x - ex), ox, y);
        for (double ey : {s.ymin, s.ymax})
          check(std::hypot(x - ex, y - ey), ox, ey + (ey == s.ymin ? -eps : eps));
      }
      check(y - s.ymin, x, s.ymin - eps);
      check(s.ymax - y, x, s.ymax + eps);
      bestClear = std::max(bestClear, dDrop);
    }
    return bestClear < 0. ? 0. : std::clamp((margin - bestClear) / margin, 0., 1.);
  }

  double edgePenaltyAt(double x, double y, double hSupport, double margin, double dropThresh) const {
    return edgePenaltyAt(x, y, hSupport, margin, dropThresh, heightAt(x, y));
  }

  double minTop() const {
    double h = kInf;
    for (const auto& s : surfaces_) h = std::min(h, s.top);
    return h;
  }

  // Course-type terrains are laid out along +x.
  bool directional() const { return kind_ >= kStairsUp; }

  Goal sampleSafeGoal(double rx, double ry, double ryaw, double cone, double standProb, std::mt19937& rng) const {
    auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    auto standGoal = [&] {
      const double r = uniform(0., .35), a = uniform(-kPi, kPi);
      const double x = rx + r * std::cos(a), y = ry + r * std::sin(a);
      return Goal{x, y, heightAt(x, y), wrapAngle(ryaw + uniform(-kPi / 6., kPi / 6.))};
    };
    if (uniform(0., 1.) < standProb) return standGoal();
    const bool dir = directional();
    const double base = dir ? 0. : ryaw;
    for (int attempt = 0; attempt < 256; ++attempt) {
      const double dist = uniform(2.8, 5.6), a = base + uniform(-cone, cone);
      const double x = rx + dist * std::cos(a), y = ry + dist * std::sin(a);
      if (dir && x < 2.6) continue;
      if (isSafe(x, y)) return Goal{x, y, heightAt(x, y), wrapAngle(a + uniform(-kPi / 3., kPi / 3.))};
    }
    return standGoal();
  }

  // Distance along the unit ray o + t d to the first terrain or floor hit (+inf on a miss).
  double raycast(const Eigen::Vector3d& o, const Eigen::Vector3d& d) const {
    const Eigen::Vector3d inv = d.cwiseInverse();
    double t = d.z() < 0. ? (kFloor - o.z()) / d.z() : kInf;
    for (const auto& s : surfaces_) {
      const double h = rayBox(o, inv, {s.xmin, s.ymin, kFloor}, {s.xmax, s.ymax, s.top});
      if (h >= 0.) t = std::min(t, h);
    }
    return t;
  }

  const std::vector<Surface>& surfaces() const { return surfaces_; }
  int kind() const { return kind_; }

 private:
  bool isSafe(double x, double y) const {
    const double h = heightAt(x, y);
    for (const auto& s : surfaces_)
      if (s.top == h && s.contains(x, y, kind_ == kBoxes ? .20 : s.inset())) return true;
    return false;
  }

  void add(double xmin, double xmax, double ymin, double ymax, double top) {
    surfaces_.push_back({xmin, xmax, ymin, ymax, top});
  }

  void platform(double top) { add(-kHalf, kHalf, -kHalf, kHalf, top); }

  void createBoxes() {
    for (const auto& s : surfaces_) {
      auto* box = world_.addBox(s.xmax - s.xmin, s.ymax - s.ymin, s.top - kFloor, 1.);
      box->setBodyType(raisim::BodyType::STATIC);
      box->setPosition(.5 * (s.xmin + s.xmax), .5 * (s.ymin + s.ymax), .5 * (s.top + kFloor));
      boxes_.push_back(box);
    }
  }

  raisim::World& world_;
  std::vector<raisim::Box*> boxes_;
  std::vector<Surface> surfaces_;
  int kind_ = kFlat;
};

}  // namespace loco
