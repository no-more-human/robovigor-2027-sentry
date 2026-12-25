"""Offline tests: no ROS installation or robot required."""
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

from sentry_navigation.escape_geometry import Grid, Motion, body_velocity, valid_goal


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def grid():
    return Grid(81, 81, .05, -2.025, -2.025, bytearray(81*81))


def mark(grid, i, j, value):
    grid.data[(40+j)*81 + 40+i] = value


def choose(grid):
    return grid.choose(0., 0., 0., .15, .35, .10, 36)


def test_open_prefers_reverse_and_rechecks(grid):
    assert choose(grid) == pytest.approx(math.pi)
    mark(grid, -9, 0, 254)
    assert grid.score(0, 0, math.pi, .15, .35, .10) is None
    assert math.cos(choose(grid)) > -.8


@pytest.mark.parametrize('i,j,cost', [
    (9, 0, 254), (9, 0, 255), (4, 6, 254), (12, 0, 254), (2, 0, 253)])
def test_blocked_corridor(grid, i, j, cost):
    mark(grid, i, j, cost)
    assert grid.score(0, 0, 0, .15, .35, .10) is None


def test_enclosed_and_edge(grid):
    for i in range(-40, 41):
        for j in range(-40, 41):
            if math.hypot(i, j) > 8:
                mark(grid, i, j, 254)
    assert choose(grid) is None
    assert grid.score(-1.8, 0, 0, .15, .35, .1) is None


def test_gradient(grid):
    for i in range(-40, 41):
        for j in range(-40, 41):
            mark(grid, i, j, max(0, min(252, 180 - 3*i)))
    assert math.cos(choose(grid)) > .9


def test_invalid_grid():
    with pytest.raises(ValueError):
        Grid(10, 10, .05, 0, 0, [])


def test_rotating_base():
    assert body_velocity(0, math.pi/2, .08) == pytest.approx((0., -.08))


def test_progress():
    m = Motion(0, 0, math.pi/2, .15, .08)
    assert m.progress(0, 0, 0) == 0
    assert m.progress(0, .15, 2.) == pytest.approx(.15)


@pytest.mark.parametrize('x,y,t', [(0., .15, 2.), (.15, 0., .1), (0., 0., 1.1)])
def test_abort_slip_jump_or_stall(x, y, t):
    with pytest.raises(ValueError):
        Motion(0, 0, 0, .15, .08).progress(x, y, t)


def test_goal_limits():
    assert valid_goal(.15, .15000000596, 4.)
    assert not valid_goal(.15, .151, 4.)
    assert not valid_goal(.15, .08, 1.)
    assert not valid_goal(.15, 0., 4.)


def test_bt_and_config():
    cfg = yaml.safe_load((ROOT/'config/nav2_omni_mppi.yaml').read_text(encoding='utf8'))
    assert 'backup' in cfg['behavior_server']['ros__parameters']['behavior_plugins']
    assert 'nav2_back_up_action_bt_node' in cfg['bt_navigator']['ros__parameters']['plugin_lib_names']
    tree = ET.parse(ROOT/'behavior_trees/navigate_with_free_recovery.xml')
    native, extra = tree.findall('.//RoundRobin/BackUp')
    assert native.get('server_name') is None
    assert extra.get('server_name') == 'move_to_free'
    assert valid_goal(*(float(extra.get(key)) for key in
                        ('backup_dist', 'backup_speed', 'time_allowance')))
    params = yaml.safe_load((ROOT/'config/move_to_free.yaml').read_text(encoding='utf8'))
    assert params['move_to_free']['ros__parameters']['directions'] == 36
