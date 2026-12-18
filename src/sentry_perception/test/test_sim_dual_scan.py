import numpy as np
from sentry_perception.sim_dual_scan import filter_xyz, pair_frames, project


def test_pairing():
    mid = [(100, 'm')]
    def pair(odin, now=170, last=0):
        return pair_frames(mid, odin, now, last, 250, 60, 65)
    assert pair([(110, 'o')]) == ((100, 'm'), (110, 'o'))
    assert pair([(20, 'old'), (98, 'best'), (140, 'other')])[1][1] == 'best'
    assert pair([(161, 'late')])[1] is None
    assert pair([], 150) is None
    assert pair([], 170)[1] is None
    assert pair([(110, 'o')], 170, 100) is None
    assert pair([(390, 'o')], 400) is None
    assert pair_frames([], [(100, 'o')], 160, 0, 250, 60, 65) is None


def test_nearest_per_bin():
    mid = project(np.array([[2.,0.,.2],[-2.,0.,.4],[0.,2.,.1]]))
    odin = project(np.array([[.75,0.,.05],[1.,0.,.1],[0.,3.,.1]]))
    result = np.minimum(mid, odin)
    assert len(result) == 720 and result[360] == .75
    assert result[0] == 2. and result[540] == 2.
    assert np.isinf(result[180]) and np.count_nonzero(odin < mid) == 1
    assert np.isinf(project(np.empty((0,3)))).all()


def test_frame_and_filters():
    transform = np.eye(4)
    transform[:3,3] = [.15,0,.3]
    data = np.array([[.55,0,-.24],[.1,0,0],[4.,0,0],[.5,0,-.3],[1.,0,.6]])
    result = filter_xyz(data, transform, .05, .65, .35, 3.5)
    np.testing.assert_allclose(result, [[.70,0,.06]])
    assert len(filter_xyz(np.array([[.26,.26,.2]]), np.eye(4), .05,.65,.35,3.5)) == 1


def test_floor_speckles():
    from sentry_perception.sim_dual_scan import suppress_floor_speckles
    points = np.array([[.5,0,.06], [.51,0,.07], [.495,0,.055], [1.,0,.06], [2.,0,.4]])
    np.testing.assert_allclose(suppress_floor_speckles(points), points[[0,1,2,4]])


def test_odin_floor_and_low_box():
    from sentry_perception.sim_dual_scan import suppress_floor_speckles
    pts = np.array([[.45,0,.052], [.45,0,.053], [.45,0,.054],
                    [.52,0,.10], [1.,0,.075], [1.01,0,.08], [1.02,0,.09],
                    [2.,0,.20]])
    out = suppress_floor_speckles(filter_xyz(pts, np.eye(4), .065, .65, .35, 3.5))
    np.testing.assert_allclose(out, pts[4:])
    assert project(out)[360] == 1.


def test_direct_merge_window():
    mid = [(100, 'mid')]
    assert pair_frames(mid, [(90, 'odin')], 170, 0, 250, 10, 65)[1] == (90, 'odin')
    assert pair_frames(mid, [(89, 'odin')], 170, 0, 250, 10, 65)[1] is None
    # A 10 cm mounting offset is still required for the same wall to overlap.
    transform = np.eye(4)
    transform[0, 3] = .1
    odin = filter_xyz(np.array([[.9, 0., .2]]), transform, .065, .65, .35, 3.5)
    mid_wall = np.array([[1., 0., .2]])
    np.testing.assert_allclose(project(odin), project(mid_wall))
