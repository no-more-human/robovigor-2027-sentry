# -*- coding: utf-8 -*-
"""启动 2027 RMUL 3V3 Gazebo Classic 赛场 + 仿真全向轮双雷达哨兵 + 可选 RViz。"""
import os
from pathlib import Path

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    sim_share = Path(get_package_share_directory("sentry_sim"))
    scene_file = sim_share / "worlds" / "sentry_map.sdf"
    spawn = yaml.safe_load((sim_share / "config/sentry_simulation.yaml").read_text(encoding="utf-8"))["spawn"]
    gazebo_env = {
        "GAZEBO_MODEL_PATH": str(sim_share / "worlds" / "models")
        + os.pathsep
        + os.environ.get("GAZEBO_MODEL_PATH", "")
    }

    return LaunchDescription(
        [
            DeclareLaunchArgument("patrol_scan", default_value="false"),
            DeclareLaunchArgument("fixed_scan", default_value="false"),
            DeclareLaunchArgument("gui", default_value="true"),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("standalone_navigation", default_value="false"),
            DeclareLaunchArgument("rviz_config", default_value=str(sim_share / "rviz/sentry_map.rviz")),
            *[DeclareLaunchArgument(axis, default_value=str(spawn[axis])) for axis in ("x", "y", "z")],
            ExecuteProcess(
                cmd=[
                    "gzserver",
                    "--verbose",
                    "-s",
                    "libgazebo_ros_init.so",
                    "-s",
                    "libgazebo_ros_factory.so",
                    str(scene_file),
                ],
                output="screen",
                additional_env=gazebo_env,
            ),
            ExecuteProcess(
                cmd=["gzclient"],
                output="screen",
                additional_env=gazebo_env,
                condition=IfCondition(LaunchConfiguration("gui")),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(sim_share / "launch" / "sentry_spawn_robot.launch.py")),
                launch_arguments={
                    "fixed_scan": LaunchConfiguration("fixed_scan"),
                    "patrol_scan": LaunchConfiguration("patrol_scan"),
                    "x": LaunchConfiguration("x"),
                    "y": LaunchConfiguration("y"),
                    "z": LaunchConfiguration("z"),
                    "standalone_navigation": LaunchConfiguration("standalone_navigation"),
                }.items(),
            ),
            Node(
                package="sentry_sim",
                executable="sentry_arena_marker.py",
                output="screen",
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                output="screen",
                parameters=[{"use_sim_time": True}],
                arguments=["-d", LaunchConfiguration("rviz_config")],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )
