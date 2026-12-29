"""Generate the optional simulation meshes from the verified assembly cache."""
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'tools/cad_import'))
import import_navigation_visuals as cad


def classify(path):
    parts = path.split('/')
    if parts[-1].startswith('RV-23-P-30511-云台电机轴连接板'):
        return 'yaw'
    if len(parts) < 3 or not parts[1].startswith('发射机构V3.0-'):
        return 'table'
    if parts[2].startswith(('发射头V3.0-', '4310电机传动铝件', 'Pitch副铝件', 'RoboMaster  C620')):
        return 'pitch'
    return 'yaw'


def parts_for(assembly):
    if cad.sha256(assembly.read_bytes()).hexdigest() != cad.ASSEMBLY_SHA256:
        raise ValueError('Re-check joint axes and component groups for changed CAD')
    original = cad.active_instances

    def named(blocks):
        for path, group, transform in original(blocks):
            if group == 'sentry_turntable':
                cad.ORIGINS[path] = (0, 0, {'table': .051, 'yaw': .196, 'pitch': .282}[classify(path)])
                yield path, path, transform

    cad.active_instances = named
    try:
        for path, vertices, faces in cad.iter_component_meshes(assembly):
            yield classify(path), path, trimesh.Trimesh(vertices * .001, faces, process=False)
    finally:
        cad.active_instances = original


def export_gray(key, model):
    """Retain the standard turntable's Collada material, units and scene bindings."""
    source = HERE.parents[1] / 'sentry_description/meshes/navigation/sentry_turntable.dae'
    root = ET.parse(source)
    ET.register_namespace('', root.getroot().tag[1:].split('}')[0])
    mesh = root.find('.//{*}mesh')
    triangles = np.asarray(model.triangles, dtype=np.float32)
    points, indices = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    normals, normal_ids = np.unique(model.face_normals.round(6), axis=0, return_inverse=True)
    for name, values in [('position', points), ('normal', normals)]:
        node = mesh.find(f"{{*}}source[@id='{name}']")
        data = node.find('{*}float_array')
        data.set('count', str(values.size))
        data.text = ' '.join(format(float(x), '.9g') for x in values.flat)
        node.find('.//{*}accessor').set('count', str(len(values)))
    faces = mesh.find('{*}triangles')
    faces.set('count', str(len(triangles)))
    pairs = np.column_stack((indices.ravel(), normal_ids.ravel().repeat(3)))
    faces.find('{*}p').text = ' '.join(map(str, pairs.ravel().tolist()))
    root.write(HERE / (key + '.dae'), encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    groups = {key: [] for key in ('table', 'yaw', 'pitch')}
    for key, path, mesh in parts_for(Path(sys.argv[1])):
        groups[key].append(mesh)
    for key, meshes in groups.items():
        model = trimesh.util.concatenate(meshes)
        print(key, len(meshes), len(model.faces), model.bounds)
        export_gray(key, model)
