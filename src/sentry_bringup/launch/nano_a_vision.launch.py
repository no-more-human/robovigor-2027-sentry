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
from launch import LaunchContext, LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("true", "1", "yes", "on")


def _build_nodes(context: LaunchContext) -> list:
    cam_share = Path(get_package_share_directory("rv_camera"))
    ser_share = Path(get_package_share_directory("rv_serial"))

    source_type = LaunchConfiguration("source_type").perform(context).strip()
    requested_direct = _parse_bool(LaunchConfiguration("direct_capture").perform(context))
    # 同进程直采仅支持大恒实车相机 (galaxy)；指定 video / synthetic 时自动回退至独立 camera_node
    use_direct_capture = requested_direct and (source_type.lower() == "galaxy")

    actions: list = []

    if requested_direct and not use_direct_capture:
        actions.append(
            LogInfo(
                msg=(
                    f"[nano_a_vision] source_type='{source_type}' 不支持同进程直采，"
                    "自动切换至独立 camera_node 话题模式"
                )
            )
        )

    if not use_direct_capture:
        actions.append(
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(cam_share / "launch" / "camera.launch.py")),
                        launch_arguments={
                            "source_type": source_type,
                            "params_file": str(cam_share / "config" / "sentry_camera.yaml"),
                        }.items(),
                    ),
                ],
            )
        )

    actions.extend(
        [
            Node(
                package="rv_autoaim",
                executable="autoaim_node",
                name="autoaim_node",
                output="screen",
                parameters=[
                    LaunchConfiguration("params_file"),
                    {
                        "web_monitor.enable": ParameterValue(
                            LaunchConfiguration("enable_web"), value_type=bool
                        ),
                        "camera.direct_capture": use_direct_capture,
                    },
                ],
            ),
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(str(ser_share / "launch" / "gimbal_bridge.launch.py")),
                        launch_arguments={
                            "serial_port": LaunchConfiguration("serial_port"),
                            "params_file": str(ser_share / "config" / "serial_params.yaml"),
                        }.items(),
                    ),
                ],
            ),
        ]
    )
    return actions


def generate_launch_description() -> LaunchDescription:
    aim_share = Path(get_package_share_directory("rv_autoaim"))

    return LaunchDescription(
        [
            DeclareLaunchArgument("source_type", default_value="galaxy"),
            DeclareLaunchArgument("serial_port", default_value="/dev/rv_gimbal"),
            DeclareLaunchArgument("enable_web", default_value="false"),
            DeclareLaunchArgument(
                "params_file", default_value=str(aim_share / "config" / "sentry_autoaim.yaml")
            ),
            DeclareLaunchArgument("direct_capture", default_value="true"),
            OpaqueFunction(function=_build_nodes),
        ]
    )
