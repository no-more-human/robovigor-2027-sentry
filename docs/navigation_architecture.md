# 双雷达感知与全向轮平地导航开发指引 (`docs/navigation_architecture.md`)

> 本子系统部署于哨兵 **Nano-B (`192.168.10.2`)**，覆盖 `sentry_sensors`、`sentry_perception`、`sentry_localization` 与 `sentry_navigation` 四个包。

---

## 一、双雷达融合与平地全向导航数据流

```mermaid
flowchart LR
    MID["Livox Mid-360S (360度 + 内置IMU)"] --> PLIO["Point-LIO 里程计"]
    MID --> FUSE["cloud_fusion_node (大Yaw实时TF投影 + 车身滤除)"]
    ODIN["Odin1 Lite (120度前向补盲)"] --> FUSE
    ENC["大Yaw编码器 (/joint_states)"] --> RSP["robot_state_publisher (实时TF)"]
    RSP --> FUSE
    FUSE -->|"/perception/obstacle_cloud"| ICP["relocalizer_node (开局重定位)"]
    FUSE --> SCAN["pointcloud_to_laserscan (360度 /scan)"]
    FUSE --> NAV["Nav2: A* + MPPI (Omni)"]
    SCAN --> NAV
    PLIO -->|"odom -> base_footprint"| NAV
    ICP -->|"map -> odom"| NAV
    KEEP["Keepout 禁区掩码"] --> NAV
    NAV -->|"/cmd_vel_nav"| MUX["twist_mux 四级速度仲裁"]
    MUX -->|"/cmd_vel"| SER["rv_serial (chassis_bridge)"]
```

### 硬性设计边界（导航组必读）
1. **双雷达分工**：`Mid-360S` 360° 视野单独喂给 `Point-LIO` 保高速小陀螺定位不丢；`Mid-360S + Odin1 Lite` 在 `sentry_perception` 中融合做全向与前向近地避障。
2. **平地三大 Keepout 红线**：全向轮哨兵**确定不爬坡**，`Keepout Filter` 掩码必须封死 **① 敌方补给禁区（入内 >3s 黄牌）、② 250mm 净高矮隧道口（必撞）、③ 200mm 高地斜坡口**。
3. **防冲撞合规（规则 R42）**：严禁主动冲撞敌方机器人，局部控制统一采用 `MPPIController (Omni 全向模型)` + `twist_mux` 速度优先级仲裁。

---

## 二、现有基线代码的痛点与导航组思考方向

当前仓库已打通 Gazebo 2027 赛场、双雷达点云投影、Keepout 掩码与 Nav2 全向配置，请导航组重点思考并解决以下实车工程问题：

### 1. 大 Yaw 高速转动下的点云旋转拖影 (`sentry_perception`)
- **现状问题**：两颗雷达均装在大 Yaw 转台上。当前 `cloud_fusion_node.py` 直接查询最新时刻 TF 做刚体变换；当大 Yaw 快速摆头或底盘高速小陀螺时，若点云帧时间戳与下位机编码器 `/joint_states` 存在几十毫秒错位，投影后的墙壁障碍物会发生旋转晃动，干扰局部代价地图。
- **思考方向**：如何对齐雷达硬件时间戳与编码器插值时刻？另外全向轮急刹俯仰时，固定 `0.08m` 高度阈值可能误切到地面，如何更稳健地分离平地与低矮障碍？

### 2. 对称赛场开局重定位与防打滑丢定位 (`sentry_localization`)
- **现状问题**：2027 RMUL `12m × 8m` 赛场中心对称，当前 `relocalizer_node.py` 仅使用二维栅格边界做基础 ICP，若上场摆放角度偏差较大容易配反或陷入局部极值；且 Mid-360S 装在旋转的大 Yaw 上，里程计坐标系需准确折算回底盘。
- **思考方向**：实车建好三维 `.pcd` 地图后，思考如何利用赛场三维高地不对称结构做 3D 点云重定位（如 `small_gicp`），以及在被意外冲撞打滑后如何安全触发重定位而不引起导航疯跑。

### 3. 小陀螺平移解耦与 100W 功率防断电 (`sentry_navigation`)
- **现状问题**：底盘功率上限 `100W`，缓冲能量仅 `60J`（耗尽直接断底盘电 5 秒！）。当前 Nav2 的最大速度/加速度为静态参数。
- **思考方向**：
  - 核对边转小陀螺边跑点时，MPPI 输出的 `(vx, vy)` 与电控底层 `follow_gimbal` 坐标分解是否严格对齐；
  - 如何根据裁判反馈的实时缓冲能量动态压低请求速度，做到“既跑得快又绝不断电”？
