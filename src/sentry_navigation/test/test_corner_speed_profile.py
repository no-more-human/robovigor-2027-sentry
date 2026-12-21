import math
from sentry_navigation.corner_speed_profile import speed_limit


def test_obstacle_braking_can_go_below_corner_minimum():
    value, reason = speed_limit(2.6, 1.3, d_front=0.5, a_brake=3.0, stop_clearance=0.45)
    assert reason == 'obstacle'
    assert math.isclose(value, math.sqrt(0.3))


def test_corner_minimum_is_preserved_without_obstacle():
    value, _ = speed_limit(2.6, 1.3, kappa=100.0)
    assert value == 1.3


def test_obstacle_at_clearance_stops():
    value, _ = speed_limit(2.6, 1.3, d_front=0.45)
    assert value == 0.0
