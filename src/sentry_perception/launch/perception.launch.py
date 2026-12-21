# -*- coding: utf-8 -*-
"""启动双雷达融合节点（+可选 /scan 二维切片）。运行平台：Nano-B / PC Sim。"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    share = Path(get_package_share_directory('sentry_perception'))
    use_sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('enable_scan', default_value='true'),
        DeclareLaunchArgument('enable_scan_near', default_value='true'),
        Node(package='sentry_perception', executable='cloud_fusion_node', name='cloud_fusion_node',
             output='screen',
             parameters=[str(share / 'config/perception_filter.yaml'), {'use_sim_time': use_sim}]),
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
             name='pointcloud_to_laserscan', output='screen',
             condition=IfCondition(LaunchConfiguration('enable_scan')),
             parameters=[str(share / 'config/sentry_pointcloud_to_scan.yaml'), {'use_sim_time': use_sim}],
             remappings=[('cloud_in', '/perception/obstacle_cloud'), ('scan', '/scan')]),
        # 近场切片：Odin 原始点云切 0.02~0.30m，专治 Mid-360S 在 1.5m 内看不见 0.2m 低结构。
        # Odin 驱动没装时这条线只是没有数据，不影响主链路。
        Node(package='pointcloud_to_laserscan', executable='pointcloud_to_laserscan_node',
             name='pointcloud_to_laserscan_near', output='screen',
             condition=IfCondition(LaunchConfiguration('enable_scan_near')),
             parameters=[str(share / 'config/sentry_scan_near.yaml'), {'use_sim_time': use_sim}],
             remappings=[('cloud_in', '/manifold/device0/cloud/raw'), ('scan', '/scan_near')]),
    ])
