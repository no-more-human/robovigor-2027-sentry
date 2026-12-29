#include "sentry_sim/patrol_sweep.hpp"
#include <cassert>
#include <cmath>

int main()
{
  using sentry_sim::sweep_targets;
  const auto initial = sweep_targets(0);
  assert(initial.rate == 0 && initial.yaw == 0 && initial.pitch == 0);
  double q = 0, pitch = 0, v = 0, w = 0;
  double peak = 0, high = 0;
  for (int i = 0; i < 600000; ++i) {
    const auto s = sweep_targets(i * 0.001);
    assert(std::abs(s.yaw) < 0.175 && std::abs(s.pitch) < 0.262);
    v += 0.001 * (12 * (s.yaw - q) - 0.38 * v - 0.02 * v) / 0.003;
    w += 0.001 * (12 * (s.pitch - pitch) - 0.30 * w - 0.01 * w) / 0.002;
    q += 0.001 * v;
    pitch += 0.001 * w;
    peak = std::max(peak, std::abs(q));
    high = std::max(high, std::abs(pitch));
    assert(std::abs(v) < 1.8 && std::abs(w) < 2.0);
  }
  assert(peak > 0.15 && peak < 0.19 && high > 0.23 && high < 0.29);
  const auto a = sweep_targets(2.395);
  const auto b = sweep_targets(3.605);
  const auto c = sweep_targets(3.895);
  assert(a.yaw < -0.174 && b.yaw > 0.174 && c.yaw < -0.174);
  assert(c.heading + c.yaw < b.heading + b.yaw);
  assert(std::abs(sweep_targets(13).heading - sweep_targets(1).heading - 6 * 3.14159265359) < 1e-6);
}
