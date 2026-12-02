"""组合启动场地、机器人、SLAM 建图、RViz 和普通键盘。

启动命令：ros2 launch sentry_bringup sentry_slam.launch.py。
Mid-360S 环视点云转成 /scan_slam，slam_toolbox 在线异步建图，
RViz 固定坐标系为 map，边遥控边实时显示 RMUL 2027 场地的栅格地图。
参数包括 gazebo/gui/keyboard/slam 与出生点、三个速度。
"""
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    """默认值来自 config/sentry_sim.yaml + sentry_sim/config/sentry_simulation.yaml。"""
    bringup = Path(get_package_share_directory('sentry_bringup'))
    sim = Path(get_package_share_directory('sentry_sim'))
    motion = Path(get_package_share_directory('sentry_motion'))
    defaults = yaml.safe_load((bringup / 'config/sentry_sim.yaml').read_text())
    defaults.update(yaml.safe_load((sim / 'config/sentry_simulation.yaml').read_text())['spawn'])
    return LaunchDescription([
        DeclareLaunchArgument('gazebo', default_value='true'),
        DeclareLaunchArgument('slam', default_value='true'),
        *[DeclareLaunchArgument(key, default_value=str(value).lower())
          for key, value in defaults.items()],
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(sim / 'launch/sentry_sim.launch.py')),
            launch_arguments={
                **{key: LaunchConfiguration(key)
                   for key in ('gazebo', 'gui', 'rviz', 'x', 'y', 'z')},
                # RViz 用建图配置：Fixed Frame 为 map，显示实时栅格地图
                'rviz_config': str(bringup / 'rviz/sentry_slam.rviz'),
            }.items()),
        # Mid-360S 环视点云 → /scan_slam；没有 Gazebo 就没有点云，跳过
        Node(
            package='pointcloud_to_laserscan',
            executable='pointcloud_to_laserscan_node',
            name='pointcloud_to_laserscan_slam',
            parameters=[str(bringup / 'config/sentry_mid360_scan.yaml'),
                        {'use_sim_time': ParameterValue(
                            LaunchConfiguration('gazebo'), value_type=bool)}],
            remappings=[('cloud_in', '/mid360s/points'), ('scan', '/scan_slam')],
            condition=IfCondition(LaunchConfiguration('gazebo')),
            output='screen'),
        # slam_toolbox 在线异步建图：发布 /map 与 map → world
        Node(
            package='slam_toolbox',
            executable='async_slam_toolbox_node',
            name='slam_toolbox',
            parameters=[str(bringup / 'config/sentry_slam.yaml'),
                        {'use_sim_time': ParameterValue(
                            LaunchConfiguration('gazebo'), value_type=bool)}],
            condition=IfCondition(LaunchConfiguration('slam')),
            output='screen'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(motion / 'launch/sentry_motion.launch.py')),
            launch_arguments={key: LaunchConfiguration(key) for key in (
                'keyboard', 'linear_speed', 'angular_speed', 'spin_speed')}.items()),
    ])
