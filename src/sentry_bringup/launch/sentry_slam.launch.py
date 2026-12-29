"""Gazebo scan and optional mapping for the standalone navigation demo."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup = Path(get_package_share_directory('sentry_bringup'))
    sim = Path(get_package_share_directory('sentry_sim'))
    return LaunchDescription([
        DeclareLaunchArgument('patrol_scan', default_value='false'),
        DeclareLaunchArgument('fixed_scan', default_value='false'),
        DeclareLaunchArgument('slam', default_value='false'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('keyboard', default_value='false', choices=['false']),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim / 'launch/sentry_sim.launch.py')),
            launch_arguments={
                'gui': LaunchConfiguration('gui'),
                'rviz': LaunchConfiguration('rviz'),
                'rviz_config': str(sim / 'rviz/sentry_slam.rviz'),
                'standalone_navigation': 'true',
                'patrol_scan': LaunchConfiguration('patrol_scan'),
                'fixed_scan': LaunchConfiguration('fixed_scan'),
            }.items(),
        ),
        Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan_slam',
            parameters=[str(bringup / 'config/sentry_mid360_scan.yaml'), {'use_sim_time': True}],
            remappings=[('cloud_in', '/mid360s/points'), ('scan', '/scan_slam')],
            output='screen',
        ),
        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            condition=IfCondition(LaunchConfiguration('slam')),
            parameters=[str(bringup / 'config/sentry_slam.yaml'), {'use_sim_time': True}],
            output='screen',
        ),
    ])
