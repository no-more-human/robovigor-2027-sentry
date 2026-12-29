"""Report new CAD surface contact pairs relative to the zero pose (not a clearance proof)."""
import math
from pathlib import Path
import sys
import trimesh
from build_meshes import parts_for


def check(assembly):
    groups = {k: trimesh.collision.CollisionManager() for k in ('table', 'yaw', 'pitch')}
    items = []
    for k, path, mesh in parts_for(assembly):
        groups[k].add_object(path, mesh)
        items.append((k, path))
    folder = Path(__file__).resolve().parents[2] / 'sentry_description/meshes/navigation'
    for name, xyz, rpy in [
        ('odin1_lite', (.1184985, .0008394, .1489), (0, 0, .012147)),
        ('mid360s', (-.1569718, .103501, .2218618), (-.83775804, 0, 1.5829433)),
    ]:
        pose = trimesh.transformations.euler_matrix(*rpy)
        pose[:3, 3] = xyz
        mesh = trimesh.load(folder / f'sentry_{name}.dae', force='mesh', process=False)
        groups['table'].add_object(name, mesh, pose)

    def contacts(yaw, pitch):
        z = trimesh.transformations.rotation_matrix(math.radians(yaw), [0, 0, 1])
        z[2, 3] = .145
        r = trimesh.transformations.rotation_matrix(math.radians(pitch), [1, .012147, 0])
        r[2, 3] = .086
        for k, name in items:
            if k != 'table':
                groups[k].set_transform(name, z if k == 'yaw' else z @ r)
        pairs = set()
        for a, b in [('table', 'yaw'), ('table', 'pitch'), ('yaw', 'pitch')]:
            pairs.update(groups[a].in_collision_other(groups[b], return_names=True)[1])
        return pairs

    zero = contacts(0, 0)
    print('Baseline pairs', len(zero))
    failures = []
    for y, p in [(i / 2, 0) for i in range(-24, 25)] + [(-20, 0), (0, .25), (0, -.25)]:
        diff = contacts(y, p) - zero
        if diff:
            print(y, p, sorted((a.split('/')[-1], b.split('/')[-1]) for a, b in diff))
            if abs(y) <= 12 and p == 0:
                failures.append(y)
    if failures:
        raise SystemExit(f'New contact within yaw test range: {failures}')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
