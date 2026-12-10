# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：Nano-A (自瞄视觉板 192.168.10.1) 一键开机总启动文件
启动栈：rv_camera (大恒相机/视频) + rv_autoaim (检测/IPPE/3D EKF/风阻弹道) + rv_serial (云台串口桥)
跨板通信 (ROS_DOMAIN_ID=1)：
  - 发布 /autoaim/target -> Nano-B (sentry_decision)
  - 订阅 /decision/vision_ctrl <- Nano-B (sentry_decision，单板步兵无此话题自动自由索敌)
================================================================================
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description() -> LaunchDescription:
    cam_share = Path(get_package_share_directory("rv_camera"))
    aim_share = Path(get_package_share_directory("rv_autoaim"))
    ser_share = Path(get_package_share_directory("rv_serial"))

    return LaunchDescription(
        [
            DeclareLaunchArgument("source_type", default_value="galaxy"),
            DeclareLaunchArgument("serial_port", default_value="/dev/rv_gimbal"),
            DeclareLaunchArgument("enable_web", default_value="false"),
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(cam_share / "launch" / "camera.launch.py")),
                        launch_arguments={"source_type": LaunchConfiguration("source_type")}.items(),
                    ),
                ],
            ),
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(aim_share / "launch" / "autoaim.launch.py")),
                        launch_arguments={"enable_web": LaunchConfiguration("enable_web")}.items(),
                    ),
                ],
            ),
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(ser_share / "launch" / "gimbal_bridge.launch.py")),
                        launch_arguments={"serial_port": LaunchConfiguration("serial_port")}.items(),
                    ),
                ],
            ),
        ]
    )
