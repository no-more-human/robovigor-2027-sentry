#pragma once

#include "sentry_sim/gimbal_math.hpp"

namespace sentry_sim
{
struct SweepTargets
{
  double heading, rate, yaw, pitch;
};

// Continuous world heading. The relative yaw travels slowly out and rapidly back.
// Pitch deliberately runs at a different period so adjacent passes cover different heights.
inline SweepTargets sweep_targets(double t)
{
  constexpr double pi = 3.141592653589793;
  constexpr double deg = pi / 180.0;
  const double a = std::clamp(t / 0.5, 0.0, 1.0);
  const double gain = a * a * (3.0 - 2.0 * a);
  const double integral = 0.5 * a * a * a * (1.0 - 0.5 * a) + std::max(0.0, t - 0.5);
  const double phase = std::fmod(t + 0.605, 1.50);
  const double u = phase < 1.21 ? phase / 1.21 : (1.50 - phase) / 0.29;
  const double yaw = 2.0 * u - 1.0;
  // With the shorter CAD travel, slow the table during the return so the
  // combined world heading actually reverses. Preserve a 90 deg/s mean.
  constexpr double edge = 0.04;
  constexpr double drop = 90.0;
  constexpr double cruise = 90.0 + drop * (0.29 - edge) / 1.50;
  const double back = std::max(0.0, phase - 1.21);
  const double rise = std::min(back, edge);
  const double fall = std::max(0.0, back - (0.29 - edge));
  const double pulse = (rise - fall) / edge;
  const double area = (rise * rise - fall * fall) / (2.0 * edge) +
    std::max(0.0, back - edge);
  const double cycles = std::floor((t + 0.605) / 1.50);
  const double heading = cruise * integral - drop * (cycles * (0.29 - edge) + area);
  const double pitch = std::asin(0.98 * std::sin(2.0 * pi * t / 1.14)) / std::asin(0.98);
  return {deg * heading, deg * (cruise * gain - drop * pulse),
    10.0 * deg * gain * yaw, 15.0 * deg * gain * pitch};
}
}  // namespace sentry_sim
