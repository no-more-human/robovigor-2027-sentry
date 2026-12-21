# `robovigor-2027-sentry` —— 2027 赛季 RMUL 3V3 哨兵机器人主仓库

> **项目定位**：面向 2027 赛季 RoboMaster 高校联盟赛（RMUL 3V3）全自主哨兵机器人（0 操作手、750 发固定弹药、2027 点阵屏小装甲板、复活“虚弱状态”回补给区刷卡机制）。
>
> **双板硬件与三兵种复用**：实车采用 **双 Jetson Orin Nano 8GB (JetPack 6.2.1)** 经车内千兆交换机有线直连（`ROS_DOMAIN_ID=1`）。其中跑在 **Nano-A** 上的 4 个 `rv_*` 通用包与导航完全解耦，未来只需替换 YAML 参数即可原样迁往步兵 (`robovigor-2027-infantry`) 与重装 (`robovigor-2027-heavy`)。

---

## 一、双 Orin Nano 硬件分工与车内局域网架构

```mermaid
flowchart LR
    subgraph Switch["车内 5 口千兆交换机 (192.168.10.0/24 | ROS_DOMAIN_ID=1)"]
        SW["Gigabit Switch"]
    end

    subgraph NanoA["Nano-A 自瞄板 (192.168.10.1)"]
        CAM["大恒相机 (USB3)"] --> RVC["rv_camera"]
        RVC --> RVA["rv_autoaim (传统自瞄)"]
        RVA <-->|"GimbalCmd / GimbalState"| GSER["rv_serial (gimbal_bridge)"]
    end

    subgraph NanoB["Nano-B 导航决策板 (192.168.10.2)"]
        SENS["sentry_sensors (双雷达驱动)"] --> PERC["sentry_perception (点云投影融合)"]
        SENS --> LOC["sentry_localization (Point-LIO + ICP)"]
        PERC --> NAV["sentry_navigation (Theta* + MPPI Omni)"]
        LOC --> NAV
        DEC["sentry_decision (py_trees 行为树)"] -->|"NavigateToPose"| NAV
        NAV -->|"/cmd_vel"| CSER["rv_serial (chassis_bridge)"]
        CSER -->|"RefereeState + 大Yaw编码器"| DEC
        CSER -->|"/joint_states"| PERC
    end

    MID["Livox Mid-360S (192.168.10.50)"] --- SW
    ODIN["Odin1 Lite (192.168.10.60)"] --- SW
    LAPTOP["赛前有线调试笔记本 (192.168.10.100)"] -.- SW
    NanoA <-->|"跨网线传 ArmorTarget 与 SentryVisionCtrl"| SW
    SW <--> NanoB

    GSER <-->|"/dev/rv_gimbal"| MCU_G["云台 STM32"]
    CSER <-->|"/dev/rv_chassis"| MCU_C["底盘 STM32 + 裁判系统"]
```

---

## 二、队员开工导览：我去哪个文件夹写代码？

每个业务包内均附有简明 `README.md`，写明了**模块要求、当前基线代码的不足与改进思考方向**。开工前请先读对应目录的 `README.md`：

| 目录路径 | 负责小组 / 权限 | 用途说明 |
| :--- | :--- | :--- |
| `.github/`、`docker/`、`scripts/` | **队长专属（严禁修改）** | PR 检查、三端 Dockerfile/Compose、宿主机固定串口与禁无线脚本、赛中录包脚本 |
| `docs/` | **全员必读** | 团队协作规范、总体架构、0xA5 串口协议、TF 坐标树、三大算法指引与检录清单 |
| `assets/`、`models/`、`third_party/`、`data/` | 工程资产与挂载区 | 机械外参记录表、`.onnx` 模型权重与类别配置、外部雷达/SLAM 仓库清单、录包视频挂载区 |
| `sim/rm_aim_sim/` | **视觉组本地仿真** | 对接开源 3D 自瞄仿真器 [`rm_aim_sim`](https://github.com/ForgetWW520/rm_aim_sim) 的共享内存桥接入口 |
| `tools/` | 工程工具箱 | CAD 网格简化 (`cad_import`)、相机标定 (`camera_calibration`)、禁区掩码生成 (`map_editor`)、虚拟串口 (`virtual_serial`) |
| `src/rv_interfaces/` | **谨慎修改（须先沟通）** | 全系统共用的 5 个 ROS 2 `.msg` 消息定义 |
| `src/rv_camera/` + `src/rv_autoaim/` | **视觉自瞄组 (Nano-A)** | 大恒相机/视频流、装甲板检测、PnP 世界系解算、EKF 反小陀螺、23.5m/s 弹道与火控 |
| `src/rv_serial/` | **电控对接组 (双板共用)** | `0xA5` 帧 CRC8/CRC16 打包与接收状态机，分别桥接云台板与底盘板 |
| `src/sentry_description/` + `src/sentry_sensors/` | **导航硬件组 (Nano-B)** | 哨兵四全向轮/大小 Yaw/双雷达 URDF 模型与 Mid-360S + Odin1 Lite 启动包 |
| `src/sentry_perception/` + `src/sentry_localization/` | **导航感知定位组 (Nano-B)** | 双雷达随大 Yaw 旋转的实时 TF 投影融合、车身自滤除、Point-LIO 与开局重定位 |
| `src/sentry_navigation/` | **导航控制组 (Nano-B)** | 2027 赛场地图与 Keepout 三大禁区、`Theta* + MPPI(Omni)` 避障与 `twist_mux` 仲裁 |
| `src/sentry_decision/` | **行为树决策组 (Nano-B)** | 100% Python (`py_trees`) 战术决策树（待命、复活解虚弱、残血撤退、受击反击、抢点控弹） |
| `src/sentry_bringup/` | 实车总入口 | `nano_a_vision.launch.py` 与 `nano_b_sentry.launch.py` |
| `src/sentry_sim/` | **导航/决策本地仿真** | Gazebo 2027 赛场、全向轮/双雷达物理插件与 `mock_referee_panel.py` 虚拟裁判台 |

---

## 三、本地调试与实车启动速查

### 1. 队员个人电脑仿真联调（硬件到货前）
- **视觉组（3D 自瞄仿真）**：克隆外部 `ForgetWW520/rm_aim_sim` 启动 `--remote` 后，按 [`sim/rm_aim_sim/README.md`](sim/rm_aim_sim/README.md) 对接 `rm_aim_sim_bridge.py` 调试 `src/rv_autoaim/`。
- **导航与决策组（Gazebo 赛场 + 虚拟裁判）**：
  ```bash
  docker compose -f docker/docker-compose.yml --profile dev-sim run --rm dev-sim
  # 容器内编译并启动 2027 赛场 + 仿真车 + Nav2 + 行为树：
  colcon build --symlink-install && source install/setup.bash
  ros2 launch sentry_sim sim_nav_decision.launch.py robot_color:=red
  # 另一终端启动虚拟裁判面板（输入 start / lowhp / weaken / hit42 观察决策反应）：
  ros2 run sentry_sim mock_referee_panel.py
  ```

### 2. 四块 Jetson Orin Nano 统一 IP 规划与 SSH 连接速查

> 默认用户名：`robovigor`（登录密码及实验室 Wi-Fi 密码见队内文档）。有线网口（实测为 `enP8p1s0`）均设 `ipv4.never-default yes` 不抢默认路由；实验室 Wi-Fi（`RoboVigor_5G`）配置静态 IP、默认网关 `192.168.1.1`、DNS `192.168.1.1,223.5.5.5`（**仅限实验室日常调试与拉取镜像，上场检录前须按赛规禁用无线**）。

| 主机名 | 兵种 / 角色 | `ROS_DOMAIN_ID` | USB-C 直连 IP | 实验室 Wi-Fi (`RoboVigor_5G`) | 车内有线 (`192.168.10.0/24`) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **`nano1`** | 步兵 自瞄板 | `2` | `192.168.55.1` | `192.168.1.51/24` | `192.168.10.11/24` |
| **`nano2`** | 重装 自瞄板 | `3` | `192.168.55.1` | `192.168.1.52/24` | `192.168.10.12/24` |
| **`nano3`** | **哨兵 Nano-A（自瞄板）** | `1` | `192.168.55.1` | `192.168.1.53/24` | `192.168.10.1/24` |
| **`nano4`** | **哨兵 Nano-B（导航决策板）** | `1` | `192.168.55.1` | `192.168.1.54/24` | `192.168.10.2/24` |

**三种场景 SSH 连接方式**：
```bash
# 场景 A：USB-C 数据线直连（4 块板统一保留默认 192.168.55.1，单台电脑勿同时插两块板）
# 附加参数可避免换插不同板子时触发 SSH 主机密钥冲突警告：
ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null robovigor@192.168.55.1

# 场景 B：实验室 Wi-Fi（电脑与板子同连 RoboVigor_5G，推荐日常多板并行调试）
ssh robovigor@192.168.1.51   # nano1（步兵）
ssh robovigor@192.168.1.52   # nano2（重装）
ssh robovigor@192.168.1.53   # nano3（哨兵 Nano-A）
ssh robovigor@192.168.1.54   # nano4（哨兵 Nano-B）

# 场景 C：车内交换机网线直连（先将本机有线口手动设为 192.168.10.100/24，不设网关）
ssh robovigor@192.168.10.1   # nano3（哨兵 Nano-A）
ssh robovigor@192.168.10.2   # nano4（哨兵 Nano-B）
ssh robovigor@192.168.10.11  # nano1（步兵）
ssh robovigor@192.168.10.12  # nano2（重装）
```

### 3. 双 Orin Nano 实车上机与启动速查（详见 [`docs/jetson_deploy.md`](docs/jetson_deploy.md)）

> **操作顺序铁律**：务必先在联网状态下完成 **拉代码 → 宿主机配置 → Docker 构建与驱动/权重准备**，所有功能验证无误后再在赛前封车阶段执行禁用无线脚本与开机自启。

1. **同步代码**：联网后在板子上执行 `cd ~/robovigor-2027-sentry && git pull`（Wi-Fi 不可用时可用 USB-C 共享网络，见部署手册）。
2. **宿主机一次性初始化（双板必做）**：
   - 调大内核 UDP 缓冲区 `net.core.rmem_max=26214400`（否则 CycloneDDS 4MB 下限会导致节点报 `rmw handle is invalid`）；
   - 安装 udev 规则 `sudo cp scripts/host/99-robovigor.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger`。
3. **首次构建镜像**（日常改 Python/YAML 无需重 build，直接 `docker restart`）：
   ```bash
   docker compose -f docker/docker-compose.yml --profile vision build   # Nano-A
   docker compose -f docker/docker-compose.yml --profile nav build      # Nano-B
   ```
4. **Nano-A 硬件与模型准备**：安装大恒 ARM64 Galaxy SDK (`libgxiapi.so` + `gxipy`)、放入 `.onnx` 权重并运行 `scripts/build_trt_engine.sh` 编译 FP16 `.engine`、更新 `sentry_autoaim.yaml` 内外参。
5. **启动容器并验收**（默认直采查 `docker logs` 中的 `capture=direct_galaxy` 与 `ros2 topic hz /gimbal/state`；如需验收 `/camera/image_raw` 话题请显式传入 `direct_capture:=false`）：
   ```bash
   # Nano-A 自瞄板 (192.168.10.1)
   docker compose -f docker/docker-compose.yml --profile vision up -d

   # Nano-B 导航决策板 (192.168.10.2)
   docker compose -f docker/docker-compose.yml --profile nav up -d
   ```
6. **赛前封车与开机自启（最后一步）**：执行 `sudo bash scripts/host/setup_dual_nano_net.sh --role <nano-a|nano-b> --iface enP8p1s0` 禁无线并启用 `robovigor-sentry.service`。

---

## 四、团队协作流程与核心文档索引

所有代码必须严格遵守 **Fork → 新建 `feat/fix` 分支 → 本地调试通过 → 发起 PR → 队长审查并上小电脑实测** 流程（详见 [`docs/TEAM_GUIDELINES.md`](docs/TEAM_GUIDELINES.md)）。

- **团队协作与实车部署**：[`docs/TEAM_GUIDELINES.md`](docs/TEAM_GUIDELINES.md) · [`docs/jetson_deploy.md`](docs/jetson_deploy.md)
- **系统、协议与坐标树**：[`docs/architecture.md`](docs/architecture.md) · [`docs/serial_protocol.md`](docs/serial_protocol.md) · [`docs/frames_and_tf.md`](docs/frames_and_tf.md)
- **三大子系统开发指引**：[`docs/autoaim_architecture.md`](docs/autoaim_architecture.md) · [`docs/navigation_architecture.md`](docs/navigation_architecture.md) · [`docs/decision_architecture.md`](docs/decision_architecture.md)
- **赛前检录与重装储备**：[`docs/checklist_rmul2027.md`](docs/checklist_rmul2027.md) · [`docs/future_rl_autoaim_plan.md`](docs/future_rl_autoaim_plan.md)
