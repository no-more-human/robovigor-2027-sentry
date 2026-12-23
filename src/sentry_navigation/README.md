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
