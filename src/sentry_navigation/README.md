# `sentry_navigation` —— 赛场地图、禁区掩码与全向轮避障导航包（导航控制组）

- **运行位置**：Nano-B (`192.168.10.2`)。
- **架构文档**：[`docs/navigation_architecture.md`](../../docs/navigation_architecture.md)
- **核心目录**：
  - `maps/rmul_2027/`：静态栅格图 (`occupancy/`) 与红/蓝双视角禁区掩码 (`keepout/`，由 `tools/map_editor/generate_rmul2027_maps.py` 生成)；
  - `config/nav2_omni_mppi.yaml`：`NavFn + use_astar`（A*）全局规划 + `MPPI (Omni)` 局部避障参数；
  - `config/twist_mux.yaml`：底盘速度四级优先级仲裁配置。

MPPI 的碰撞模型使用局部代价地图的圆形半径。若启用 `consider_footprint`，需先在局部代价地图配置实测多边形轮廓。Nano-B 控制器订阅底盘桥的 `/chassis/odom`，独立仿真 `navigation.launch.py use_sim_time:=true` 与联合仿真均将控制器和 BT 导航器的里程计订阅重映射至 Gazebo 的 `/odom`。可通过 `ros2 node info /controller_server` 核对。

## 代码要求与硬性红线
1. 全向轮哨兵**确定只走平地、不爬坡**，`Keepout Filter` 必须封死 **① 敌方补给禁区（防 >3s 黄牌）、② 250mm 矮隧道、③ 200mm 高地斜坡**。
2. 局部规划必须严格规避主动冲撞敌方机器人（规则 R42）。

## 现有问题与队员改进方向（请自行思考调优）
1. **小陀螺边走边转时的速度参考系问题**：当底盘开启高速小陀螺时，Nav2 MPPI 算出的 `(vx, vy)` 是在 `base_footprint` 系还是大 Yaw 系？请结合下位机 `follow_gimbal` 解算逻辑（见 `rv_serial`）在 Gazebo 与实车上验证方向是否跑偏。
2. **底盘 100W 功率与 60J 缓冲限制**：当前 `vx_max=2.2 m/s` 仅为仿真初值，若实车大步加减速导致缓冲能量耗尽，裁判系统会直接断底盘电 5 秒！请思考如何根据实时 `chassis_buffer_energy_j` 动态约束速度上限。
3. **狭窄通道死锁与尸体绕行**：当敌方战亡机器人停在中央控制区入口时，MPPI 采样参数与膨胀半径如何调校才能既不撞活车吃牌、又不至于原地卡死？

## 在隔离仿真中测试全向脱困

本包的 Python 节点直接提供 `/move_to_free`（`nav2_msgs/action/BackUp`）。原生 `/backup` 继续由 Nav2 提供。无需额外的 ROS 包或工作空间。适用于主导航 `navigation.launch.py`，独立演示入口 `sentry_navigation.launch.py` 不受影响。

### 编译与检查

在 Ubuntu 22.04 / ROS 2 Humble 的项目根目录执行。限定发现范围，避免加载 sim 目录下的同名包。

```bash
cd ~/robovigor-2027-sentry
source /opt/ros/humble/setup.bash
(cd src/sentry_navigation && python3 -m pytest -q test/test_move_to_free.py)
colcon build --base-paths src --packages-select sentry_navigation --symlink-install
source install/setup.bash
ros2 pkg prefix sentry_navigation
ros2 pkg executables sentry_navigation
ros2 launch sentry_navigation navigation.launch.py --show-args
```

检查可执行列表含 move_to_free，启动参数含 free_recovery。如果缺少依赖，检查 python3-yaml、tf2_ros_py、nav2_msgs 和项目原有依赖是否已安装。每个终端都要加载相同环境。

### 手动验证

使用无实车桥接的仿真域。先启动仿真、定位和感知，确认 /clock、/odom、odom → base_footprint 和传感器正常。若已有导航栈，关闭旧导航后再运行以下命令。不要同时启动两套导航。

```bash
ros2 launch sentry_navigation navigation.launch.py use_sim_time:=true free_recovery:=manual
```

另开已加载相同环境的终端，检查动作服务器只有一个，局部地图 frame_id 为 odom，限速器订阅 /cmd_vel_nav_raw。核实局部地图显示墙体、动态障碍物及禁区。禁止同时发送普通导航、倒车或遥控目标，同一速度话题上的发布者不具备互斥功能。

```bash
ros2 action info /move_to_free
ros2 topic echo /local_costmap/costmap_raw --field header --once
ros2 topic info /cmd_vel_nav_raw -v
ros2 action send_goal /move_to_free nav2_msgs/action/BackUp '{target: {x: 0.15, y: 0.0, z: 0.0}, speed: 0.08, time_allowance: {sec: 4, nanosec: 0}}' --feedback
```

第一轮在开阔区域查看 /cmd_vel_nav_raw、/cmd_vel_nav、/cmd_vel 和 /odom。距离取 x 的绝对值，方向由评分决定。全空同分时优先后退。后方堵住应改向，四周封闭应失败并发零速。途中封路、取消、TF 丢失、地图停止更新、时钟暂停和无进展均需验证停车。地图时间新鲜并不保证传感器或禁区掩码有效，低代价禁区不一定会被当成硬障碍。未验证实车或制动距离。

### 自动恢复和调参

手动检查通过后重启主导航，把 manual 改成 auto。仅替换单目标 NavigateToPose 的默认行为树。显式指定其他树的目标不会用本树。RoundRobin 依次尝试清图、旋转、等待、原生倒退和全向脱困，首次失败不一定触发全向脱困。改回 off 或省略参数可恢复原配置。启用时必须使用仿真时间。

在 config/move_to_free.yaml 中分别试 18、36、72 个方向。固定车头、起点、障碍布局，比较成功率、最小间距和耗时。margin 是终点之外的额外检查距离，默认 0.10 m，按制动实验调整。半径读取局部图 robot_radius 和 footprint_padding 之和，最低 0.35 m。先用 test/test_move_to_free.py 中的车身边缘障碍用例理解半径的影响。不要通过缩小半径或绕开限速器来提高成功率。
