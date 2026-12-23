# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：队员 PC 一键联合仿真总入口 (sim_nav_decision.launch.py)
启动全链路：
  1. Gazebo 2027 RMUL 3V3 赛场 + 全向轮双雷达仿真哨兵 (sentry_sim)
  2. 双雷达点云融合 + 360° /scan 切片 (sentry_perception)
  3. RMUL 2027 Keepout 禁区掩码 + A* + MPPI(Omni) + twist_mux (sentry_navigation)
本入口保留原文件名，仅启动导航仿真，不启动战术决策。
================================================================================
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import SetRemap


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("sentry_sim"))
    perc_share = Path(get_package_share_directory("sentry_perception"))
    nav_share = Path(get_package_share_directory("sentry_navigation"))

    return LaunchDescription(
        [
            DeclareLaunchArgument("robot_color", default_value="red"),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(sim_share / "launch" / "sentry_sim.launch.py")),
                launch_arguments={
                    "gui": LaunchConfiguration("gui"),
                    "rviz": LaunchConfiguration("rviz"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(perc_share / "launch" / "perception.launch.py")),
                launch_arguments={"use_sim_time": "true", "enable_scan": "true"}.items(),
            ),
            GroupAction([
                # Gazebo's OmniDrive publishes wheel feedback on /odom.
                SetRemap(src="/chassis/odom", dst="/odom"),
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(str(nav_share / "launch" / "navigation.launch.py")),
                    launch_arguments={
                        "use_sim_time": "true",
                        "robot_color": LaunchConfiguration("robot_color"),
                    }.items(),
                ),
            ]),
            # sentry_decision 已清空待重写；完成后恢复此处的 decision.launch.py 引入
        ]
    )
