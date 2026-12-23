# -*- coding: utf-8 -*-
"""
模块职责：启动定位栈 —— Point-LIO (可选，需 third_party 编译) + ICP 重定位节点
运行平台：Nano-B；use_point_lio:=false 时仅启动 relocalizer（轮速里程计/仿真 odom 供 odom->base_footprint）。
TF：Point-LIO 发布 odom->body；此处用静态 TF body->base_footprint (单位变换) 衔接，使 odom->base_footprint 连通。
"""
from pathlib import Path

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.conditions import IfCondition
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _start(context):
    share = Path(get_package_share_directory('sentry_localization'))
    use_sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    color = LaunchConfiguration('robot_color').perform(context)
    use_lio = IfCondition(LaunchConfiguration('use_point_lio')).evaluate(context)
    simulation = IfCondition(LaunchConfiguration('use_sim_time')).evaluate(context)
    wheel = IfCondition(LaunchConfiguration('wheel_odom')).evaluate(context)
    actions = [Node(package='sentry_localization', executable='relocalizer_node', name='relocalizer_node',
                    output='screen',
                    parameters=[str(share / 'config/icp_relocalization.yaml'),
                                {'use_sim_time': use_sim, 'robot_color': color,
                                  'wheel_odom': wheel and not use_lio and not simulation}])]
    if use_lio:
        try:
            get_package_share_directory('point_lio')
            actions.append(Node(package='point_lio', executable='pointlio_mapping', name='point_lio',
                                output='screen',
                                parameters=[str(share / 'config/point_lio_mid360.yaml'), {'use_sim_time': use_sim}]))
            actions.append(Node(package='tf2_ros', executable='static_transform_publisher',
                                arguments=['--frame-id', 'body', '--child-frame-id', 'base_footprint']))
        except PackageNotFoundError:
            actions.append(LogInfo(msg='[sentry_localization] point_lio 未安装 (third_party.repos)，跳过里程计'))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('use_point_lio', default_value='true'),
        DeclareLaunchArgument('wheel_odom', default_value='false',
                              description='Check chassis bridge epochs for real wheel TF without Point-LIO'),
        DeclareLaunchArgument('robot_color', default_value='red'),
        OpaqueFunction(function=_start),
    ])
