# -*- coding: utf-8 -*-
"""rv_autoaim 传统自瞄核心算法包导出入口。

采用 PEP 562 惰性导出：`import rv_autoaim.trackers.robot_ekf` 不会连带导入 OpenCV /
rclpy / Flask，便于在 PC 上单独跑纯 NumPy 滤波器单元测试；`from rv_autoaim import
RobotSpinEKF` 仍然保持原有用法。
"""
from importlib import import_module
from typing import Any

__all__ = [
    "ArmorDetection",
    "BaseArmorDetector",
    "ArmorPose3D",
    "ArmorPoseSolver",
    "KalmanCV3D",
    "RobotSpinEKF",
    "BallisticSolution",
    "ProjectileSolver",
    "AimControlOutput",
    "TraditionalAimSolver",
]

_EXPORTS = {
    "ArmorDetection": ("rv_autoaim.detectors.base_detector", "ArmorDetection"),
    "BaseArmorDetector": ("rv_autoaim.detectors.base_detector", "BaseArmorDetector"),
    "ArmorPose3D": ("rv_autoaim.pnp.pose_solver", "ArmorPose3D"),
    "ArmorPoseSolver": ("rv_autoaim.pnp.pose_solver", "ArmorPoseSolver"),
    "KalmanCV3D": ("rv_autoaim.trackers.kalman_cv", "KalmanCV3D"),
    "RobotSpinEKF": ("rv_autoaim.trackers.robot_ekf", "RobotSpinEKF"),
    "BallisticSolution": ("rv_autoaim.ballistics.projectile_solver", "BallisticSolution"),
    "ProjectileSolver": ("rv_autoaim.ballistics.projectile_solver", "ProjectileSolver"),
    "AimControlOutput": ("rv_autoaim.solver.aim_and_fire_solver", "AimControlOutput"),
    "TraditionalAimSolver": ("rv_autoaim.solver.aim_and_fire_solver", "TraditionalAimSolver"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
