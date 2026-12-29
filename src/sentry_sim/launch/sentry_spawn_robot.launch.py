# -*- coding: utf-8 -*-
"""生成 Gazebo 仿真哨兵机器人，发布 URDF 描述与里程计的静态父坐标系。"""
from pathlib import Path
import xml.etree.ElementTree as ET
import xacro
import yaml

from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def patrol_model(robot):
    """Modify only the in-memory Gazebo copy. Keep pitch rigid pending CAD review."""
    for link, part in [('gimbal_yaw_link', 'table'), ('small_yaw_link', 'yaw')]:
        mesh = robot.find(f"link[@name='{link}']/visual/geometry/mesh")
        mesh.set('filename', f'package://sentry_sim/patrol/{part}.dae')
    small = robot.find("link[@name='small_yaw_link']")
    small.append(ET.fromstring("""
        <visual name="pitch_locked">
          <origin xyz="0 0 0.086"/>
          <geometry><mesh filename="package://sentry_sim/patrol/pitch.dae"/></geometry>
          <material name="turntable_gray"/>
        </visual>"""))
    # Illustrative simulation inertia, not identified motor parameters.
    small.find('inertial/mass').set('value', '0.4')
    small.find('inertial/inertia').attrib.update(ixx='0.003', iyy='0.002', izz='0.003')
    joint = robot.find("joint[@name='small_yaw_joint']")
    joint.set('type', 'revolute')
    ET.SubElement(joint, 'limit', lower='-0.20943951', upper='0.20943951',
                  effort='0.6', velocity='0.65')
    ET.SubElement(joint, 'dynamics', damping='0.02')
    plugin = robot.find(".//plugin[@name='sentry_gimbal_stabilizer']")
    ET.SubElement(plugin, 'patrol').text = 'true'


def enable_sweep(robot):
    """Gazebo-only pitch axis through the two CAD supports at chassis z=282 mm."""
    small = robot.find("link[@name='small_yaw_link']")
    visual = small.find("visual[@name='pitch_locked']")
    small.remove(visual)
    visual.remove(visual.find('origin'))
    visual.set('name', 'pitch_head')
    head = ET.SubElement(robot, 'link', name='patrol_pitch_link')
    head.append(visual)
    head.append(ET.fromstring("""
        <inertial>
          <mass value="0.20"/>
          <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.002"/>
        </inertial>"""))
    robot.append(ET.fromstring("""
        <joint name="patrol_pitch_joint" type="revolute">
          <parent link="small_yaw_link"/><child link="patrol_pitch_link"/>
          <origin xyz="0 0 0.086"/>
          <axis xyz="-0.999926 -0.012147 0"/>
          <limit lower="-0.314159" upper="0.314159" effort="0.8" velocity="2.0"/>
          <dynamics damping="0.01"/>
        </joint>"""))
    camera = robot.find("joint[@name='front_camera_fixed']")
    if camera is not None:
        camera.find('parent').set('link', 'patrol_pitch_link')
        origin = camera.find('origin')
        x, y, z = map(float, origin.get('xyz').split())
        origin.set('xyz', f'{x} {y} {z - .086}')
    robot.find("joint[@name='small_yaw_joint']/limit").set('velocity', '1.8')


def anchor_chassis(robot, x, y):
    """World joint takes the spawn offset once, for both Gazebo and RViz."""
    ET.SubElement(robot, 'link', name='world')
    joint = ET.SubElement(robot, 'joint', name='scan_anchor', type='fixed')
    ET.SubElement(joint, 'parent', link='world')
    ET.SubElement(joint, 'child', link='base_footprint')
    ET.SubElement(joint, 'origin', xyz=f'{float(x)} {float(y)} 0.001')
    for index in range(1, 5):
        wheel = robot.find(f"joint[@name='wheel_{index}_joint']")
        wheel.set('type', 'fixed')
        for tag in ('axis', 'limit', 'dynamics'):
            entry = wheel.find(tag)
            if entry is not None:
                wheel.remove(entry)
    for gazebo in robot.findall('gazebo'):
        for drive in gazebo.findall("plugin[@name='sentry_omni_drive']"):
            gazebo.remove(drive)
    plugin = robot.find(".//plugin[@name='sentry_gimbal_stabilizer']")
    ET.SubElement(plugin, 'fixed_scan').text = 'true'


def _spawn(context):
    sim_share = Path(get_package_share_directory("sentry_sim"))
    desc_share = Path(get_package_share_directory("sentry_description"))
    model_file = sim_share / "urdf" / "sentry_sim.urdf.xacro"
    config = yaml.safe_load((sim_share / "config" / "sentry_simulation.yaml").read_text(encoding="utf-8"))

    standalone = LaunchConfiguration("standalone_navigation").perform(context) == "true"
    robot = ET.fromstring(xacro.process_file(
        str(model_file), mappings={"standalone_navigation": str(standalone).lower()}
    ).toxml())
    patrol = LaunchConfiguration("patrol_scan").perform(context) == "true"
    fixed = LaunchConfiguration("fixed_scan").perform(context) == "true"
    if patrol or fixed:
        patrol_model(robot)
    if patrol and not fixed:
        enable_sweep(robot)
    if fixed:
        anchor_chassis(robot, LaunchConfiguration("x").perform(context),
                       LaunchConfiguration("y").perform(context))
    for mesh in robot.findall(".//mesh"):
        uri = mesh.get("filename")
        package, relative = uri.removeprefix("package://").split("/", 1)
        path = Path(get_package_share_directory(package)) / relative
        if not path.is_file():
            raise FileNotFoundError(f"Missing robot mesh: {path}")
        mesh.set("filename", path.as_uri())
    for plugin in robot.findall(".//plugin"):
        if plugin.get("filename") in ("libsentry_gimbal_stabilizer.so", "libsentry_omni_drive.so"):
            library = Path(get_package_prefix("sentry_sim")) / "lib" / plugin.get("filename")
            if not library.is_file():
                raise FileNotFoundError(f"Build sentry_sim before launch: {library}")
            plugin.set("filename", str(library))
    description = ET.tostring(robot, encoding="unicode")

    odom_parent = "world" if standalone else "map"
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(desc_share / "launch" / "sentry_description.launch.py")),
            launch_arguments={
                "robot_description": description,
                "use_sim_time": "true",
                "rviz": "false",
                "preview_joints": "false",
            }.items(),
        ),
        # 独立仿真导航由 AMCL 或 SLAM 发布 map -> world。
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="sim_odom_parent_tf",
            arguments=["--frame-id", odom_parent, "--child-frame-id", "odom", "--x", "0", "--y", "0", "--z", "0"],
            output="screen",
        ),
        Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            output="screen",
            arguments=[
                "-entity",
                config["entity"],
                "-topic",
                "/sentry_description/robot_description_physics",
                "-x",
                "0" if fixed else LaunchConfiguration("x"),
                "-y",
                "0" if fixed else LaunchConfiguration("y"),
                "-z",
                "0" if fixed else LaunchConfiguration("z"),
                "-timeout",
                "120.0",
            ],
        ),
    ]


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("sentry_sim"))
    config = yaml.safe_load((sim_share / "config/sentry_simulation.yaml").read_text(encoding="utf-8"))
    return LaunchDescription([
        DeclareLaunchArgument("patrol_scan", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("fixed_scan", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("standalone_navigation", default_value="false", choices=["true", "false"]),
        *[DeclareLaunchArgument(axis, default_value=str(value)) for axis, value in config["spawn"].items()],
        OpaqueFunction(function=_spawn),
    ])
