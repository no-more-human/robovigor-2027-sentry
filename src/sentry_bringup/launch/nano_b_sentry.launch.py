# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：Nano-B (双雷达导航与行为树决策板 192.168.10.2) 一键开机总启动文件
启动栈：
  1. sentry_description  : 整车 URDF 与实时 TF 树 (base_footprint -> ... -> 双雷达)
  2. rv_serial           : chassis_bridge_node (底盘速度下发 + 大 Yaw 编码器 + 裁判状态)
  3. sentry_sensors      : Mid-360S (360°) + Odin1 Lite (120°前向补盲) 双雷达驱动
  4. sentry_perception   : 大 Yaw 实时点云投影 + CropBox 车身自滤除 + 障碍融合
  5. sentry_localization : Mid-360S Point-LIO 里程计 + 启动区 ICP 重定位 (map->odom)
  6. sentry_navigation   : RMUL 2027 地图 + Keepout 三大禁区 + A* + MPPI(Omni) + twist_mux
  战术决策待重写，当前不启动。
================================================================================
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _chassis(context, ser_share):
    use_lio = IfCondition(LaunchConfiguration("use_point_lio")).evaluate(context)
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(ser_share / "launch" / "chassis_bridge.launch.py")),
        launch_arguments={
            "serial_port": LaunchConfiguration("serial_port"),
            "params_file": LaunchConfiguration("params_file"),
            "publish_odom_tf": "false" if use_lio else "true",
        }.items(),
    )]


def generate_launch_description() -> LaunchDescription:
    desc_share = Path(get_package_share_directory("sentry_description"))
    ser_share = Path(get_package_share_directory("rv_serial"))
    sens_share = Path(get_package_share_directory("sentry_sensors"))
    perc_share = Path(get_package_share_directory("sentry_perception"))
    loc_share = Path(get_package_share_directory("sentry_localization"))
    nav_share = Path(get_package_share_directory("sentry_navigation"))

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_color", default_value="red"),
            DeclareLaunchArgument("serial_port", default_value="/dev/rv_chassis"),
            DeclareLaunchArgument(
                "params_file", default_value=str(ser_share / "config" / "serial_params.yaml"),
                description="Chassis bridge parameter file",
            ),
            DeclareLaunchArgument("enable_mid360", default_value="true"),
            DeclareLaunchArgument("enable_odin", default_value="true"),
            DeclareLaunchArgument("use_point_lio", default_value="true"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(desc_share / "launch" / "sentry_description.launch.py")
                ),
                launch_arguments={"use_sim_time": "false", "rviz": "false", "preview_joints": "false"}.items(),
            ),
            OpaqueFunction(function=_chassis, args=[ser_share]),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(sens_share / "launch" / "dual_lidar.launch.py")),
                launch_arguments={
                    "enable_mid360": LaunchConfiguration("enable_mid360"),
                    "enable_odin": LaunchConfiguration("enable_odin"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(perc_share / "launch" / "perception.launch.py")),
                launch_arguments={"use_sim_time": "false"}.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(loc_share / "launch" / "localization.launch.py")),
                launch_arguments={
                    "use_sim_time": "false",
                    "use_point_lio": LaunchConfiguration("use_point_lio"),
                    "wheel_odom": "true",  # Used only when the chassis bridge owns odom TF.
                    "robot_color": LaunchConfiguration("robot_color"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(nav_share / "launch" / "navigation.launch.py")),
                launch_arguments={
                    "use_sim_time": "false",
                    "robot_color": LaunchConfiguration("robot_color"),
                }.items(),
            ),
            # Keep ceasefire asserted until a reviewed tactical controller replaces this guard.
            Node(package="sentry_bringup", executable="navigation_ceasefire",
                 respawn=True, respawn_delay=0.5, output="screen"),
        ]
    )
