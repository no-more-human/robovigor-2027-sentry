# `sentry_sim` —— 2027 RMUL 3V3 PC 本地联合仿真与虚拟裁判包

本包整合了原 `sentry_map`（2027 RMUL 3V3 `12m × 8m` 赛场 Gazebo 模型）与 `sentry_sim`（四全向轮力矩插件、大 Yaw 稳定插件、Mid-360S + Odin1 Lite 双雷达仿真 Xacro），并新增 `mock_referee_panel.py` 虚拟裁判调试面板。

> **车端隔离说明**：`docker/Dockerfile.jetson.nav` 编译时通过 `--packages-skip sentry_sim` 自动跳过本包，不占用 Orin Nano 8GB 任何资源。

## 启动导航仿真（未启用战术决策）
```bash
# 终端 1：启动 Gazebo 赛场 + 仿真双雷达哨兵 + Nav2 MPPI(Omni)
ros2 launch sentry_sim sim_nav_decision.launch.py robot_color:=red

# 终端 2：启动虚拟裁判面板，仅发布模拟裁判消息，不触发自主导航
ros2 run sentry_sim mock_referee_panel.py
```

## 独立仿真导航（Gazebo + AMCL + Nav2）

这个入口使用从 RoboVigor 迁入的 RMUL 2027 栅格地图和 Nav2 参数，在 RViz 中可直接发送导航目标。运行环境为 Ubuntu 22.04、ROS 2 Humble 和 Gazebo Classic 11，需要可用的图形会话以渲染仿真雷达。

首次从仓库根目录执行以下命令，构建独立的仿真工作空间。

```bash
source /opt/ros/humble/setup.bash
sudo apt install python3-colcon-common-extensions python3-yaml python3-numpy \
  ros-humble-gazebo-dev ros-humble-gazebo-ros-pkgs \
  ros-humble-xacro ros-humble-robot-state-publisher ros-humble-rviz2 \
  ros-humble-navigation2 ros-humble-nav2-bringup \
  ros-humble-pointcloud-to-laserscan ros-humble-slam-toolbox
colcon --log-base log/sim-navigation build \
  --build-base build/sim-navigation --install-base install/sim-navigation \
  --symlink-install \
  --base-paths src/sentry_description src/sentry_sim src/sentry_bringup src/sentry_navigation
```

以后在仓库根目录运行下面的命令。用 RViz 的 **Nav2 Goal** 在空闲区域选点。

```bash
source /opt/ros/humble/setup.bash
source install/sim-navigation/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=77
ros2 launch sentry_sim sentry_sim_navigation.launch.py
```

也可以在两个已加载同一工作空间和 ROS 环境变量的终端，分别运行原命令。

```bash
# 终端 1
ros2 launch sentry_bringup sentry_slam.launch.py slam:=false keyboard:=false rviz:=false
# 终端 2
ros2 launch sentry_navigation sentry_navigation.launch.py
```

排查时可在同一 ROS 环境下检查 `/clock`、`/scan_slam`、`/map` 和 `/sentry_sim/cmd_vel`。坐标链依次为 `map → world → odom → base_footprint → base_link`。AMCL 的初始平面坐标与场地中的默认出生点 `(1.25, 6.75)` 一致。
