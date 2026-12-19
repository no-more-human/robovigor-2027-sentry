"""Standalone Gazebo diagnostic for the RMUL map aligned to world.

Use only with the bundled world and WorldPose odometry. No AMCL or SLAM.
Never run alongside sentry_sim_navigation.launch.py.
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from nav2_common.launch import RewrittenYaml
from launch_ros.actions import Node, SetRemap
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    bringup = Path(get_package_share_directory('sentry_bringup'))
    nav = Path(get_package_share_directory('sentry_navigation'))
    nav2 = Path(get_package_share_directory('nav2_bringup'))
    params = str(nav / 'config/nav2_params.yaml')
    map_file = str(nav / 'maps/rmul_2027/occupancy/rmul_2027_map.yaml')
    mask = ParameterValue(
        [str(nav / 'maps/rmul_2027/keepout/rmul_2027_keepout_'),
         LaunchConfiguration('robot_color'), '.yaml'], value_type=str)
    fixed_params = RewrittenYaml(
        source_file=params, convert_types=True,
        param_rewrites={
            f'{name}.{name}.ros__parameters.keepout_filter.enabled': 'true'
            for name in ('global_costmap', 'local_costmap')
        })
    clock = {'use_sim_time': True}
    fusion = Path(get_package_share_directory('sentry_perception')) / 'config/sim_dual_scan.yaml'
    return LaunchDescription([
        DeclareLaunchArgument('robot_color', default_value='red', choices=['red', 'blue']),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        GroupAction([
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(bringup / 'launch/sentry_slam.launch.py')),
                launch_arguments={
                    'gui': LaunchConfiguration('gui'), 'rviz': 'false',
                    'slam': 'false', 'keyboard': 'false',
                }.items()),
        ]),
        # Standalone spawn already publishes identity world -> odom.
        # The map YAML origin locates pixel (0,0) and is NOT this transform.
        Node(package='tf2_ros', executable='static_transform_publisher',
             name='sim_map_world', parameters=[clock],
             arguments=['--frame-id', 'map', '--child-frame-id', 'world',
                        '--x', '0', '--y', '0', '--z', '0',
                        '--roll', '0', '--pitch', '0', '--yaw', '0']),
        Node(package='nav2_map_server', executable='map_server', name='map_server',
             output='screen', parameters=[clock, {'yaml_filename': map_file}]),
        Node(package='nav2_map_server', executable='map_server', name='keepout_mask_server',
             parameters=[clock, {'yaml_filename': mask, 'topic_name': '/keepout_filter_mask'}]),
        Node(package='nav2_map_server', executable='costmap_filter_info_server',
             name='costmap_filter_info_server',
             parameters=[clock, {'type': 0, 'filter_info_topic': '/costmap_filter_info',
                                 'mask_topic': '/keepout_filter_mask', 'base': 0.0, 'multiplier': 1.0}]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_localization', output='screen',
             parameters=[clock, {'autostart': True, 'node_names': [
                 'map_server', 'keepout_mask_server', 'costmap_filter_info_server']}]),
        Node(package='sentry_perception', executable='sim_dual_scan', name='sim_dual_scan',
             parameters=[str(fusion), {'use_sim_time': True, 'expect_fixed_world': True}], output='screen'),
        GroupAction([
            SetRemap(src='cmd_vel_smoothed', dst='/sim_nav/request'),
            SetRemap(src='behavior_server:cmd_vel', dst='/sim_nav/request'),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(nav2 / 'launch/navigation_launch.py')),
                launch_arguments={
                    'use_sim_time': 'true', 'autostart': 'true',
                    'params_file': fixed_params, 'use_composition': 'False',
                }.items()),
        ]),
        Node(package='sentry_navigation', executable='sim_guard', name='sim_guard',
             parameters=[params, clock], output='screen'),
        Node(package='rviz2', executable='rviz2', parameters=[clock],
             arguments=['-d', str(nav2 / 'rviz/nav2_default_view.rviz')],
             condition=IfCondition(LaunchConfiguration('rviz')), output='screen'),
    ])
