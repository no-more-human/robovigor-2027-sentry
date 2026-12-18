from sentry_navigation.sim_guard import speed_limit, spin_command
import math

def test_braking():
    for x,y in [(1,0),(0,1),(-1,0),(0,-1),(.6,.8)]:
        for d in [.4,.6,1.,1.29,2.]:
            v=speed_limit([(x*d,y*d)],x,y,.45,.3,1.5)
            assert abs(v*.3+v*v/3-max(0,d-.45))<1e-7
    assert math.isinf(speed_limit([(0,.5),(-.3,0)],1,0,.45,.3,1.5))

def test_spin():
    assert spin_command(0,1,2,1,True,.35)==.35
    for args in [(.2,2,1,True),(1,.8,1,True),(1,2,.9,True),(1,2,1,False)]:
        assert spin_command(.1,*args,.35)==.1
    assert spin_command(.6,1,2,1,True,.35)==.6


def test_box_corner():
    from sentry_navigation.sim_guard import motion_limit
    def check(vx, vy, ax=0., ay=0.):
        return motion_limit([(.42, 0.)], vx, vy, ax, ay, .45, .30, 1.5, 1.2)
    assert check(.3, 0) == (0., 'blocked')
    assert check(-.2, 0) == (1., 'clear')
    assert check(0., .2) == (1., 'clear')
    assert check(-.2, 0., .3) == (0., 'braking')
    assert check(0., 0.) == (1., 'no_translation')
    assert check(math.nan, 0.) == (0., 'invalid_velocity')
    assert motion_limit([(.55,0.)], 0., .4, 0., 0., .45, .3, 1.5, 1.2) == (1., 'clear')


def test_slide():
    from sentry_navigation.sim_guard import corner_step, motion_limit
    # Synthetic box face at the reported distance. Actual beam bearings unknown.
    pts = [(-.448, i*.01) for i in range(-50,51)]
    assert motion_limit(pts,-.96,-.69,0,0,.45,.30,1.5,1.2)==(0.,'blocked')
    grid = (-1.,-1.,.05,40,40,[0]*1600)
    def check(points=pts, path=((0.,0.),(.08,-.43)), m=grid, yaw=0.):
        return corner_step(points, (0.,0.,yaw), path, m, .45,.30,1.5,1.2)
    x,y = check()
    assert x>0 and y<0 and math.hypot(x,y)<=.160001
    assert check(m=(*grid[:-1],[-1]*1600)) is None
    assert check(m=(*grid[:-1],[99]*1600)) is None
    assert check(path=[]) is None
    assert check(points=pts+[(.448,0.)]) is None
    assert check(path=((0.,0.),(-.45,0.))) is None
    x,y=check(points=[(b,-a) for a,b in pts],yaw=math.pi/2)
    assert x<0 and y<0


def test_sparse_path_slide():
    from sentry_navigation.sim_guard import corner_step, motion_limit
    grid = (-1., -1., .05, 40, 40, [0]*1600)
    x = y = 0.
    for _ in range(30):
        pts = [(-.448-x, j*.01-y) for j in range(-50,51)]
        vx, vy = corner_step(pts, (x,y,0.), [(0.,0.),(.08,-.43),(.10,-.8)],
                             grid, .45, .30, 1.5, 1.2)
        assert motion_limit(pts,vx,vy,0.,0.,.45,.3,1.5,1.2)[0] == 1.
        x += vx*.1
        y += vy*.1
    assert x > 0 and y < -.3


def test_close_face_release():
    from sentry_navigation.sim_guard import corner_step, motion_limit
    face = [(.367, j*.01) for j in range(-50,51)]
    def step(points, costs, release=True):
        return corner_step(points, (0.,0.,0.), [(0.,0.),(.6,0.)],
                           (-1.,-1.,.05,40,40,costs), .45,.3,1.5,1.2,release=release)
    grid = [0]*1600
    assert motion_limit(face,1.2,0,0,0,.45,.3,1.5,1.2)==(0.,'blocked')
    assert step(face,grid,False) is None
    vx,vy = step(face,grid)
    assert vx < 0 and math.hypot(vx,vy) <= .10001
    assert step(face+[(-.37,0.)],grid) is None
    for cost in [-1,99,100]:
        assert step(face,[cost]*1600) is None
    assert step([(.5,0.)],grid) is None
