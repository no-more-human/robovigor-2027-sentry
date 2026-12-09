# 传统自瞄架构与视觉组开发指引 (`docs/autoaim_architecture.md`)

> 本子系统部署于哨兵 **Nano-A (`192.168.10.1`)**，由 `rv_camera + rv_autoaim + rv_serial(gimbal_bridge)` 组成，与底盘导航完全解耦，未来直接复用于步兵与重装。

---

## 一、自瞄全链路架构与模块边界

```mermaid
flowchart LR
    CAM["rv_camera (大恒相机 / 本地视频)"] -->|"BGR8 + 时间戳"| DET["detectors/ (检测四角点 + 灭灯过滤)"]
    DET -->|"ArmorDetection [TL,TR,BR,BL]"| PNP["pnp/pose_solver.py (PnP + IMU转世界系)"]
    IMU["GimbalState (云台IMU四元数 + 实测弹速)"] --> PNP
    PNP -->|"世界系三维坐标与法向角"| TRK["trackers/ (kalman_cv / robot_ekf)"]
    TRK -->|"目标中心/速度/自转角速度"| SOLV["solver/aim_and_fire_solver.py (超前预测 + 选板火控)"]
    IMU --> BALL["ballistics/projectile_solver.py (23.5m/s 弹道)"]
    BALL <--> SOLV
    CTRL["Nano-B SentryVisionCtrl (禁火/转头/扫描)"] --> SOLV
    SOLV -->|"GimbalCmd (0x0401)"| SER["rv_serial"]
    TRK -->|"ArmorTarget (跨网线)"| DEC["Nano-B 决策树"]
```

### 硬性接口要求（队员开发中严禁破坏）
1. **唯一右手系 FLU 标准**：世界系与云台系均为 `+X` 前、`+Y` 左、`+Z` 上；**Yaw 向左逆时针为正 (`+rad`)，Pitch 抬头向上为正 (`+rad`)**。已彻底清除老代码在自瞄和串口重复取负号与重复死区的 Bug。
2. **严禁引入重型训练依赖上车**：Orin Nano 仅 8GB 共享内存，实车推理代码严禁 `import torch / ultralytics`。
3. **哨兵弹速红线**：2027 规则 17mm 初速上限 `25.0 m/s`（超速锁枪 15s），已将老代码错误的 `12.0 m/s` 修正为默认 `23.5 m/s`。

---

## 二、现有基线代码的痛点与视觉组思考方向

仓库当前已搭好全链路可运行骨架，但要在正赛高强度对抗中稳定命中，请视觉组重点攻关以下问题（**请自行调研、推导并在 `rm_aim_sim` 中验证**）：

### 1. 2027“主动发光点阵屏小装甲板”检测与高速推理 (`detectors/`)
- **现状问题**：2027 赛季 3V3 全场仅装 4 块小装甲板，且中心改为点阵发光屏。旧版 `best_256n_legacy2026.onnx` 基于静态贴纸矩形框训练，面对发光点阵极易漏检或误判；同时 `lightbar_refiner.py` 采用固定阈值，受地板反光和运动模糊影响较大；`onnxruntime` 在 Nano 上的推理延迟也高于原生 TensorRT。
- **思考方向**：
  - 实物到货后，对比“直接训练关键点网络回归 4 个灯条角点”与“检测框 + 传统灯条几何精修”哪种在点阵图案变化时更稳？
  - 如何准确识别断电灭灯的战亡机器人，防止把宝贵的 **750 发固定弹药** 倾泻在尸体上？
  - 如何封装纯 TensorRT (`.engine`) 推理类替换默认会话，将单帧推理耗时压进 `3 ms` 以内？

### 2. 中远距离四点 PnP 姿态跳变 (`pnp/pose_solver.py`)
- **现状问题**：小装甲板物理尺寸仅 `135mm × 55mm`，在 `4~7m` 处图像占比极小，角点 1~2 像素误差就会导致共面四点 PnP 出现测距抖动和法向角双解翻转。
- **思考方向**：地面机器人的装甲板相对水平面具有固定的安装仰倾角（约 `15°`），思考如何利用这一物理几何约束在解算或角度重投影阶段约束自由度、抑制法向角跳变。

### 3. 变速小陀螺状态估计与火控延迟补偿 (`trackers/` & `solver/`) —— 第一轮优化已完成
- **已完成**：`robot_ekf.py` 升级为 10 维连续相位 EKF（θ 不再按 90° 硬跳，r0/r1 入状态），
  加入 4 自由度马氏门限、目标 ID 确认、自适应 Q、各向异性 R、角速度第二帧初始化与协方差输出；
  `autoaim_node.py` 按图像时间戳 SLERP 对齐 IMU、按预测位置关联检测、实测 `state_age`；
  注意：若图像时间戳超出 256 帧 IMU 缓存范围，`_quat_at` 会回退到最近端点姿态而不做
  SLERP，且该端点时间差目前不参与停火门控，标定时需确认缓存覆盖足够；
  `aim_and_fire_solver.py` 加入距离自适应俯仰窗口、协方差门控、`r·ω` 前馈、迟滞与限频。
- **仍待做**：世界系原点仍在云台（缺底盘平移补偿）；匀角速模型可用 CT/CA IMM 或角加速度状态
  进一步升级；多目标 filter bank、`rm_aim_sim` 闭环和实车延迟/半径标定尚未完成。
- **验证**：`python -m unittest discover -s src/rv_autoaim/test -v`（30 个纯 NumPy 用例），
  详见 [`docs/kalman_optimization.md`](kalman_optimization.md)。
