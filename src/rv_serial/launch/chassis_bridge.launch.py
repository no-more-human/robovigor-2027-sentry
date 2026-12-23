# -*- coding: utf-8 -*-
"""启动 Nano-B 底盘与裁判系统串口桥接节点 (chassis_bridge_node)。"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _bridge(context):
    overrides = {"serial_port": LaunchConfiguration("serial_port")}
    # Standalone launches keep the YAML/node default unless explicitly overridden.
    publish_tf = LaunchConfiguration("publish_odom_tf").perform(context)
    if publish_tf:
        overrides["publish_odom_tf"] = IfCondition(publish_tf).evaluate(context)
    return [Node(
        package="rv_serial",
        executable="chassis_bridge_node",
        name="chassis_bridge_node",
        output="screen",
        parameters=[LaunchConfiguration("params_file"), overrides],
    )]


def generate_launch_description() -> LaunchDescription:
    share = Path(get_package_share_directory("rv_serial"))
    default_cfg = str(share / "config" / "serial_params.yaml")
    return LaunchDescription(
        [
            DeclareLaunchArgument("params_file", default_value=default_cfg),
            DeclareLaunchArgument("serial_port", default_value="/dev/rv_chassis"),
            DeclareLaunchArgument("publish_odom_tf", default_value=""),
            OpaqueFunction(function=_bridge),
        ]
    )
