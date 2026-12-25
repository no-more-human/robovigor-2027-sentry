# -*- coding: utf-8 -*-
"""
模块职责：启动导航栈 —— 栅格地图 + Keepout 掩码 + A* 全局规划 + MPPI(Omni) 局部控制 + twist_mux
运行平台：Nano-B / PC Sim (use_sim_time:=true)
订阅：/scan、/perception/obstacle_cloud、TF(map->odom->base_footprint)
发布：/cmd_vel_nav (Nav2) -> twist_mux -> /cmd_vel；/keepout_filter_mask、/costmap_filter_info、/map
Action：/navigate_to_pose（可由 send_goal 调用）
参数：robot_color:=red|blue 选择对应红/蓝方 Keepout 掩码（封锁对方补给区）。
"""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _nodes(context):
    share = Path(get_package_share_directory('sentry_navigation'))
    maps = share / 'maps/rmul_2027'
    color = LaunchConfiguration('robot_color').perform(context).lower()
    keepout_yaml = maps / f'keepout/rmul_2027_keepout_{"blue" if color == "blue" else "red"}.yaml'
    params = str(share / 'config/nav2_omni_mppi.yaml')
    use_sim = ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)
    common = {'use_sim_time': use_sim}
    simulation = IfCondition(LaunchConfiguration('use_sim_time')).evaluate(context)
    recovery = LaunchConfiguration('free_recovery').perform(context)
    extra_nodes = []
    bt_params = [params, common]
    if recovery != 'off':
        if not simulation:
            raise RuntimeError('free_recovery requires use_sim_time:=true')
        import yaml
        local = yaml.safe_load(Path(params).read_text(encoding='utf-8'))[
            'local_costmap']['local_costmap']['ros__parameters']
        if not (local['global_frame'] == 'odom' and local['robot_base_frame'] == 'base_footprint'
                and local['track_unknown_space'] and local['always_send_full_costmap']
                and not local.get('footprint') and 'keepout_filter' in local['plugins']
                and local['keepout_filter']['enabled']):
            raise RuntimeError('Check local costmap before enabling free_recovery')
        radius = max(0.35, local['robot_radius'] + local['footprint_padding'])
        extra_nodes.append(Node(
            package='sentry_navigation', executable='move_to_free', name='move_to_free',
            output='screen', parameters=[str(share / 'config/move_to_free.yaml'),
                                         common, {'radius': radius}]))
        if recovery == 'auto':
            bt_params.append({'default_nav_to_pose_bt_xml': str(
                share / 'behavior_trees/navigate_with_free_recovery.xml')})
    odom_remaps = [('/chassis/odom', '/odom')] if simulation else []
    lifecycle_nodes_a = ['map_server', 'keepout_mask_server', 'costmap_filter_info_server']
    lifecycle_nodes_b = ['controller_server', 'planner_server', 'behavior_server', 'bt_navigator']
    return [
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[params, common, {'yaml_filename': str(maps / 'occupancy/rmul_2027.yaml')}]),
        Node(package='nav2_map_server', executable='map_server', name='keepout_mask_server', output='screen',
             parameters=[params, common, {'yaml_filename': str(keepout_yaml)}]),
        Node(package='nav2_map_server', executable='costmap_filter_info_server',
             name='costmap_filter_info_server', output='screen', parameters=[params, common]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_maps',
             output='screen', parameters=[common, {'autostart': True, 'node_names': lifecycle_nodes_a}]),
        # 控制器发的原始指令走 _raw，过了限速节点才落到 twist_mux 听的 /cmd_vel_nav
        Node(package='nav2_controller', executable='controller_server', output='screen',
             parameters=[params, common], remappings=[('cmd_vel', 'cmd_vel_nav_raw')] + odom_remaps),
        # 拐角速度剖面：直道跑满 / 拐角收油。纯指令缩放，不改 MPPI 任何参数。
        # 链路: controller_server -> cmd_vel_nav_raw -> 本节点 -> cmd_vel_nav -> twist_mux
        Node(package='sentry_navigation', executable='corner_speed_limiter',
             name='corner_speed_limiter', output='screen',
             parameters=[str(share / 'config/corner_speed_limiter.yaml'), common]),
        Node(package='nav2_planner', executable='planner_server', name='planner_server', output='screen',
             parameters=[params, common]),
        # 恢复动作（backup/spin）也走 _raw：贴着障碍倒车同样该受"近场限速"保护
        Node(package='nav2_behaviors', executable='behavior_server', name='behavior_server', output='screen',
             parameters=[params, common], remappings=[('cmd_vel', 'cmd_vel_nav_raw')]),
        *extra_nodes,
        Node(package='nav2_bt_navigator', executable='bt_navigator', name='bt_navigator', output='screen',
             parameters=bt_params, remappings=odom_remaps),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager', name='lifecycle_manager_nav',
             output='screen', parameters=[common, {'autostart': True, 'node_names': lifecycle_nodes_b}]),
        Node(package='twist_mux', executable='twist_mux', output='screen',
             parameters=[str(share / 'config/twist_mux.yaml'), common],
             remappings=[('cmd_vel_out', '/cmd_vel')]),
        # 行走自转：决策树给"意图"(/chassis/spin_gear_cmd)，这里按"在不在动"决定实际档位。
        # 在走 → 转；停稳/到点 → 0。前提：底盘桥 cmd_frame=base，否则自转会让行进方向打转。
        Node(package='sentry_navigation', executable='travel_spin',
             name='travel_spin', output='screen',
             parameters=[str(share / 'config/travel_spin.yaml'), common]),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('robot_color', default_value='red'),
        DeclareLaunchArgument('free_recovery', default_value='off',
                              choices=['off', 'manual', 'auto']),
        OpaqueFunction(function=_nodes),
    ])
