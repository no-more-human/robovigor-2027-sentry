"""Offline checks for simulation model assembly and scan logic without ROS."""
import ast
import math
from pathlib import Path
from types import SimpleNamespace as Obj
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, names):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    tree.body = [item for item in tree.body if getattr(item, 'name', '') in names]
    scope = dict(math=math, ET=ET, Node=object, Time=type('Time', (), {'from_msg': staticmethod(lambda stamp: stamp)}), TransformException=LookupError)
    exec(compile(tree, path, 'exec'), scope)
    return Obj(**{key: scope[key] for key in names})


scan = definitions('scripts/patrol_scan.py', ('sweep', 'clearance', 'Patrol'))


def test_model():
    xml = ET.parse(ROOT.parent / 'sentry_description/urdf/gimbal.xacro').getroot()
    ET.SubElement(xml, 'plugin', name='sentry_gimbal_stabilizer')
    definitions('launch/sentry_spawn_robot.launch.py', ('patrol_model',)).patrol_model(xml)
    paths = [node.get('filename').split('/')[-1] for node in xml.iter('mesh')]
    assert sorted(paths) == ['pitch.dae', 'table.dae', 'yaw.dae']
    for name in paths:
        file = ROOT / 'patrol' / name
        asset = ET.parse(file)
        assert asset.find('.//{*}diffuse/{*}color').text == '0.13 0.15 0.18 1'
        assert asset.find('.//{*}triangles').get('material') == 'paint'
        assert asset.find('.//{*}instance_material').get('target') == '#paint'
    joint = xml.find("joint[@name='small_yaw_joint']")
    assert joint.get('type') == 'revolute'
    assert .175 < float(joint.find('limit').get('upper')) <= math.radians(12)


def test_scan():
    values = [scan.sweep(i*.02, 1.) for i in range(30000)]
    assert min(values) < -.139 and max(values) > .139
    assert all(abs(q) <= math.radians(8) for q in values)
    assert max(abs(a-b) for a, b in zip(values, values[1:])) < .4*.02
    assert scan.sweep(2, .38) == 0
    assert abs(scan.sweep(2, .48)) < abs(scan.sweep(2, 1))


def test_gates():
    node = object.__new__(scan.Patrol)
    node.now = lambda: 10.
    node.last_goal = -1
    stamp = Obj(nanoseconds=10**10)
    status = Obj(status=2, goal_info=Obj(stamp=stamp))
    msg = Obj(status_list=[status])
    node.navigation(msg)
    assert node.engaged
    status.status = 4
    node.navigation(msg)
    assert node.engaged
    node.recover(msg)
    node.estop = node.spin = False
    node.localized = True
    node.referee(Obj(game_progress=4, current_hp=200, chassis_power_on=True, is_weakened=False))
    origin = Obj(position=Obj(x=-1., y=-1.), orientation=Obj(w=1.))
    header = Obj(stamp=stamp, frame_id='world')
    node.grid = Obj(header=header, data=[0]*400,
                    info=Obj(width=20, height=20, resolution=.1, origin=origin))
    tf = Obj(header=header, transform=Obj(translation=Obj(x=0., y=0.)))
    node.tf = Obj(lookup_transform=lambda *args: tf)
    assert node.space(10) > .6
    for flag in ('estop', 'spin', 'recovery'):
        setattr(node, flag, True)
        assert node.space(10) == 0
        setattr(node, flag, False)
    assert node.space(10.6) == 0
    node.grid.data[213] = 100
    assert node.space(10) < .39
    status.status = 5
    node.navigation(msg)
    assert not node.engaged


def test_fixed_chassis():
    helpers = definitions('launch/sentry_spawn_robot.launch.py', ('patrol_model', 'anchor_chassis'))
    xml = ET.parse(ROOT.parent / 'sentry_description/urdf/sentry.urdf').getroot()
    gazebo = ET.SubElement(xml, 'gazebo')
    ET.SubElement(gazebo, 'plugin', name='sentry_omni_drive')
    plugin = ET.SubElement(gazebo, 'plugin', name='sentry_gimbal_stabilizer')
    helpers.patrol_model(xml)
    helpers.anchor_chassis(xml, 1.25, 6.75)
    assert plugin.findtext('fixed_scan') == 'true'
    assert xml.find(".//plugin[@name='sentry_omni_drive']") is None
    anchor = xml.find("joint[@name='scan_anchor']")
    assert anchor.get('type') == 'fixed'
    assert anchor.find('origin').get('xyz') == '1.25 6.75 0.001'
    assert anchor.find('parent').get('link') == 'world'
    assert anchor.find('child').get('link') == 'base_footprint'
    movable = {j.get('name') for j in xml.findall('joint') if j.get('type') != 'fixed'}
    assert movable == {'small_yaw_joint', 'gimbal_yaw_joint'}
    for j in xml.findall('joint'):
        if j.get('name').startswith('wheel_'):
            assert j.find('limit') is None


def test_navigation_three_axes():
    helpers = definitions('launch/sentry_spawn_robot.launch.py', ('patrol_model', 'enable_sweep'))
    xml = ET.parse(ROOT.parent / 'sentry_description/urdf/sentry.urdf').getroot()
    gazebo = ET.SubElement(xml, 'gazebo')
    ET.SubElement(gazebo, 'plugin', name='sentry_omni_drive')
    ET.SubElement(gazebo, 'plugin', name='sentry_gimbal_stabilizer')
    helpers.patrol_model(xml)
    helpers.enable_sweep(xml)
    assert xml.find(".//plugin[@name='sentry_omni_drive']") is not None
    assert xml.find("joint[@name='scan_anchor']") is None
    assert len([j for j in xml.findall('joint') if j.get('type') != 'fixed']) == 7
    assert xml.find("joint[@name='patrol_pitch_joint']/parent").get('link') == 'small_yaw_link'
    assert xml.find("joint[@name='front_camera_fixed']/parent").get('link') == 'patrol_pitch_link'
    for name in ('mid360s_link_fixed', 'odin1_lite_mount_link_fixed'):
        assert xml.find(f"joint[@name='{name}']/parent").get('link') == 'gimbal_yaw_link'
    assert len([m for m in xml.iter('mesh') if m.get('filename').endswith('/pitch.dae')]) == 1


def test_nav_entry_and_scan_topics():
    src = ROOT.parent
    entry = (ROOT / 'launch/sentry_sim_navigation.launch.py').read_text(encoding='utf8')
    assert "'patrol_scan': 'true'" in entry and "'fixed_scan': 'false'" in entry
    assert 'sentry_navigation.launch.py' in entry and 'sentry_slam.launch.py' in entry
    for p in (src / 'sentry_bringup/launch/sentry_slam.launch.py', ROOT / 'launch/sentry_sim.launch.py'):
        tree = ast.parse(p.read_text(encoding='utf8'))
        assert any(isinstance(n, ast.Call) and getattr(n.func, 'id', '') == 'LaunchConfiguration'
                   and n.args[0].value == 'patrol_scan' for n in ast.walk(tree))
    cfg = (src / 'sentry_navigation/config/nav2_params.yaml').read_text(encoding='utf8')
    assert 'scan_topic: /scan_slam' in cfg
    assert '/scan_slam' in (src / 'sentry_bringup/launch/sentry_slam.launch.py').read_text(encoding='utf8')
