"""Offline tests: no ROS installation or robot required."""
import math
import struct
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest
import yaml

from sentry_navigation.escape_geometry import Grid, Motion, body_velocity, valid_goal


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('value', [0.005, 0.1])
def test_float32_resolution_limits(value):
    received, = struct.unpack('f', struct.pack('f', value))
    assert Grid(1, 1, received, 0, 0, [0]).resolution == received


@pytest.mark.parametrize('value', [0.004999, 0.100001, math.nan])
def test_invalid_resolution(value):
    with pytest.raises(ValueError):
        Grid(1, 1, value, 0, 0, [0])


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
    assert params['move_to_free']['ros__parameters']['directions'] == 72

def test_three_exits_and_wraparound():
    from sentry_navigation.escape_geometry import sectors, rank
    # 索引 0 指向车后，跨 0 的扇区也是同一个出口。
    scores = [None] * 72
    for i in [*range(6, 14), *range(20, 24), *range(40, 60)]:
        scores[i] = (0, 0.)
    assert [len(g) for g in sectors(scores)] == [8, 4, 20]
    assert rank(scores, 11) in (49, 50)
    wrapped = [(0, 0.), (0, 0.), None, None, None, None, None, (0, 0.)]
    assert list(sectors(wrapped)) == [[7, 0, 1]]
    assert rank(wrapped, 11) == 0


def test_extreme_sectors():
    from sentry_navigation.escape_geometry import rank
    assert rank([None]*72, 11) is None
    assert rank([(0, 0.)]*72, 11) == 0
    assert rank([None, (2, 150.), None, None], 11) == 1
    assert rank([(1, 100.), (0, 0.), (1, 100.), (1, 100.)], 11) == 1


def test_cost_can_outweigh_width():
    from sentry_navigation.escape_geometry import rank
    scores = [None]*72
    scores[2:10] = [(0, 0.)]*8
    scores[30:50] = [(11, 252.)]*20
    assert rank(scores, 11) in (5, 6)


def test_ranking_never_selects_blocked_direction():
    from sentry_navigation.escape_geometry import rank, sectors
    for mask in range(256):
        scores = [(0, 0.) if mask & (1 << i) else None for i in range(8)]
        valid = [i for i, score in enumerate(scores) if score is not None]
        assert sorted(i for g in sectors(scores) for i in g) == valid
        assert (rank(scores, 11) in valid) if valid else rank(scores, 11) is None


def test_weights_and_centering():
    from sentry_navigation.escape_geometry import rank, Weights
    for v in (float('nan'), -0.1, 1.01):
        with pytest.raises(ValueError):
            Weights(width=v)
    with pytest.raises(ValueError):
        Weights(0., 0., 0., 0.)
    scores = [None]*72
    scores[0] = (0, 0.)
    scores[10:21] = [(0, 30.)]*11
    assert rank(scores, 11) == 15
    assert rank(scores, 11, Weights(1., 0., 0., 0.)) == 0


def test_actual_config_and_recheck(grid):
    from sentry_navigation.escape_geometry import Weights
    cfg = yaml.safe_load((ROOT/'config/move_to_free.yaml').read_text(encoding='utf8'))
    params = cfg['move_to_free']['ros__parameters']
    assert params['visualize'] is True
    weights = Weights(**params['weights'])
    mark(grid, -9, 0, 254)
    for yaw in (0., math.pi/2, math.pi, -math.pi/2):
        angles, scores, idx = grid.scan(0., 0., yaw, .15, .35, params['margin'],
                                        params['directions'], weights)
        assert idx is not None and scores[idx] is not None
        assert grid.score(0., 0., angles[idx], .15, .35, .10) == scores[idx]
    mark(grid, 0, 0, 254)
    assert grid.score(0., 0., angles[idx], .15, .35, .10) is None
