# 卡尔曼滤波优化记录与后续路线 (`docs/kalman_optimization.md`)

> 适用范围：`src/rv_autoaim`（Nano-A 自瞄链路）
> 状态：**代码已改完，纯 NumPy 单元测试 30/30 通过；尚未做实车/仿真闭环标定。**
> 最后更新：2026-12-07

---

## 一、这次到底改了什么

### 1. `trackers/robot_ekf.py`：9 维 → 10 维、连续相位、鲁棒门限

| 项目 | 旧实现 | 新实现 |
| :--- | :--- | :--- |
| 状态 | `[xc,vx,yc,vy,zc,vz,θ,ω,r]` | `[xc,vx,yc,vy,zc,vz,θ,ω,r0,r1]` |
| 换板 | 选最近角度后 `θ += k·90°` 硬跳，并交换状态外的 `another_r` | 把 yaw 新息折叠到 `±step/2`，**θ 连续**；r0/r1 是正式状态，按板号选列 |
| 奇偶板高度 | `dz_pair` 硬维护（物理上 2027 四板等高，属于错误建模） | 删除，统一 `zc` |
| 野值 | 位置跳变 >1.2 m 或非有限就整机 `init_from_armor()` | 4 自由度马氏门限（`χ²=18.47`，99.9%），拒收 + `P*=1.05`；连续 5 帧才重建 |
| 目标切换 | `target_id` 形参完全没用 | **同一候选 ID** 连续 2 帧有效观测才重建；候选 ID 改变或缺测帧都会清零确认计数；未确认且 `lost_sec > max_lost_sec` 时 reset |
| 观测噪声 R | 固定 5 cm / 8°，且用“到世界原点距离” | 由 `distance_m`、`reproj_error_px`、`f_px`、板宽在线构造，**径向/切向各向异性** |
| 过程噪声 Q | 固定 | NIS（总新息 + yaw 通道）驱动，只允许放大到 1.0~4.0 倍，避免把 Q 压小造成滞后 |
| 角速度初值 | 恒为 0，第一圈容易滑过 45° 锁错板 | 用**两次有效观测之间的累计时间**算相位差；超过 `0.5·step/max_yaw_rate` 则禁用差分初始化；**马氏门限通过后才提交** ω/协方差 |
| 数值 | `inv(S)`、P 不对称、θ 不归一化 | `solve` + 对称化 + Joseph + 兜底；θ 每步 wrap；半径/ω 物理夹紧 |
| 诊断 | 无 | `last_nis`、`last_nis_yaw`、`last_gate_d2`、`last_plate_index`、`rejected_measurements`、`target_switches`、`q_scale` |
| 不确定度 | 不对外 | `predict_center_covariance()`、`center_sigma_at()`、`yaw_sigma_at()` |

关键实现点：

```python
# 连续相位换板：k 只用于选半径/高度，不改变 θ
phase_err = wrap_rad(yaw_meas - self.x[6])
plate_index = round(phase_err / self.step_angle) % armor_num
yaw_residual = wrap_period(phase_err, self.step_angle)   # ±45°
```

```python
# 观测模型必须用 θ + k·step，而不是 θ
plate_yaw = theta + k * step
hx = [xc + r_k*cos(plate_yaw), yc + r_k*sin(plate_yaw), zc, plate_yaw]
```

> 旧代码因为“每帧把 θ 重定位到当前板”才可以直接用 θ；改成连续相位后，如果 H 仍写
> `cos(θ)` 会立刻把中心拉偏——这是本次调试中实际踩到的坑，已在单元测试中锁定。

### 2. `trackers/kalman_cv.py`：保底跟踪器不再“一拒收就清零速度”

- 门限失败：拒收 + 膨胀 P，连续 5 帧才 `init_state()`；
- NaN/非有限观测走与丢帧相同的 `predict + lost_sec` 路径；
- R 同样按距离/像素噪声/重投影误差构造（径向/切向各向异性）；
- 增加 NIS 驱动的 Q 放大、`predict_center_covariance()`/`center_sigma_at()`；
- 明确文档：CV 对自转目标是原理性失配，不能当“万能保底”。

### 3. `autoaim_node.py`：输入链路与关联

1. **IMU 时间对齐**：缓存最近 256 帧 `(stamp, quat)`，按图像 `header.stamp` 做 SLERP；
   `MultiThreadedExecutor(2)` + 独立 callback group，避免 200 Hz 云台回调被推理阻塞。
   火控只读取同一条 `GimbalState` 的原子快照（yaw/pitch/角速度同源），位姿仍用图像时间戳
   插值；两者分别代表“图像时刻”和“求解时刻”，通过 `state_age` / `solve_time` 对齐。
2. **检测关联**：不再只按“画面中心最近”，而是先与 EKF 预测的 4 块装甲板做
   `3D 距离 + 0.15·相位差` 关联，门限 `0.85 m`；旧目标连续丢失 ≥50 ms 才允许锁新目标。
3. **state_age**：在检测 + IPPE PnP + 跟踪器更新**全部完成后**再计算 `now_ros − image_stamp`，
   确保 Nano 上十几到几十毫秒的推理耗时被超前量真实补偿；保留真实正年龄，不再因
   `>1.0 s` 回退为 `0`，由 `solve_ekf/solve_cv` 按 `max_state_age_sec` 统一限幅；
   `pipeline_latency_sec` 仍只表示命令通路延迟。过期图像丢弃/停火策略尚未定义。
4. **R 输入**：把 `pose.distance_m`、`pose.reproj_error_px` 传给滤波器。
5. **KF 参数**：`q_pos/q_vel/r_xyz/gate/adaptive_q/...` 全部从 YAML 注入，修掉
   “切到 kalman_cv 后调参全失效”的问题。
6. **ArmorTarget**：补齐 `target_yaw_rad`；`locked` 在丢帧 >100 ms 后置 false；
   `confidence` 随丢帧指数衰减。
7. **source_timestamp**：写入图像回调开始时的 `perf_counter()`，**不是相机采图时间**；
   `GimbalCmd.msg` 虽声明为“相机采图单调时钟时间戳”，但 `camera_node.py` 当前未保留
   采图时间，因此该字段无法计入“采图→回调开始”的延迟。图像 header 时间还用于：
   IMU 姿态插值、`state_age` 计算，以及用相邻帧 header 时间戳计算 `dt` 并传给
   EKF/CV 跟踪器，作为预测步长和 `lost_sec` 丢失计时依据。

   实际 `dt` 规则（`_compute_frame_dt`）：
   - 首帧固定使用 `dt = 0.01 s`，没有 `perf_counter()` 间隔；
   - header 时间戳无效（非有限值或 `<= 0`）时，使用 `perf_counter()` 间隔，并清空
     上一帧 header 时间戳，下一帧仍回退 `perf_counter()`；
   - 相邻 header 差值不在 `(0, 5.0]` 秒内时，使用 `perf_counter()` 间隔；
   - 最终 `dt` 限制在 `[0.0001, 0.2]` 秒。

   跟踪器在无观测时把 `dt` 累加到 `lost_sec`，因此排查丢失计时必须按**限幅后的 `dt`**
   计算，而不是按实际帧间隔推算。例如相邻两帧 header 间隔 1 s 且第二帧缺测时，
   `lost_sec` 只增加 0.2 s，默认 `max_lost_sec=0.35` 不会因此触发重置。
8. **安全停机**：`/gimbal/state` 无样本或超过 `gimbal_timeout_sec`（默认 0.10 s）时，
   不把求解结果发给 `GimbalCmd`，改为 `mode=0 / fire=0 / 速度前馈=0 / 不锁定目标`；
   `SentryVisionCtrl.force_ceasefire` 与最终发布共用同一短锁，发布前复核停火状态与
   **本次决策所用快照 A** 的年龄（不是发布瞬间最新的 B），避免求解后到达的停火或
   求解耗时超时仍发布旧 `fire=1`；
   全零/NaN/极小四元数直接丢弃且不刷新快照时间戳；停机分支同时清零
   `reset_fire_readiness()`（不清选板/小陀螺状态）。

### 4. `solver/aim_and_fire_solver.py`：火控真正使用滤波器的时间/协方差

- `dt_lead = state_age + pipeline_latency + t_fly`（三帧不动点迭代）；
- 出膛时刻云台角预测：
  - `use_gimbal_velocity_prediction=false` 时直接使用当前角，不执行外推；
  - 启用时先按 `max_yaw_rate_ff_rad_s` 限幅角速度，再计算
    `当前角 + 角速度 × (gimbal_age_sec + pipeline_latency)`（先把快照 A 外推到求解时刻，
    再加命令通路延迟；弹丸出膛后云台转动不再改变弹道方向；目标角仍包含飞行时间）；
- 当前帧未接受有效观测时 `measurement_updated=False`：仍可输出滑行轨迹用于显示，
  但强制 `fire=0` 并清零连续许可计数；
- 俯仰窗口按装甲板半高投影随距离收紧：`min(pitch_window, atan2(0.5·H·scale, d) + margin)`；
- 协方差门控：`σ_lateral ≤ max_aim_sigma_m` 且 `σ_yaw ≤ max_yaw_sigma_rad`；
  使用“当前状态”1σ（配置注释已同步），避免把 `q_vel/q_vyaw` 的机动先验积分到命中时刻
  而永远不开火；机动风险由窗口/限频控制；
- 本地限频使用求解/发布时刻的单调时钟，不使用推理开始前的 `t0`；
- 小陀螺模式/选板加迟滞；yaw 前馈加入 `r·ω` 切向项；
- 本地限频 `min_fire_interval_sec`、连续窗口帧数 `fire_window_frames`；
- `aim_point_world_m` 返回真实瞄准点（小陀螺模式为“正对本车”的过板点）。

### 5. `pnp/pose_solver.py`

- 新增 `slerp_quat()`，供节点按图像时间戳插值 IMU；
- `solve()` 增加可选时序先验 `yaw_prior_rad / yaw_prior_period_rad / yaw_prior_weight`，
  在 IPPE 双解选择时增加“与 EKF 预测相位（按 90° 取模）的偏差”代价，默认关闭。

### 6. 配置 / 可观测性 / 测试

- `sentry_autoaim.yaml`：新增门限、自适应 Q、关联、时间基准、限频、迟滞、不确定度等参数；
- `infantry/heavy`：补全 tracker/fire_control 覆盖项，并标注半径/延迟必须实测；
- Web Monitor HUD 增加 `σ_xy / σ_yaw / NIS / Rej / dT_imu / dT_img`；
- 新增 `src/rv_autoaim/test/test_trackers.py`（30 个用例；本地 `unittest` 运行，不改 `.github/`）；
- `rv_autoaim/__init__.py` 改为 PEP 562 惰性导出，纯滤波器测试不再需要 OpenCV/ROS。

---

## 二、验证结果（纯 NumPy，合成轨迹）

运行：

```bash
python -m unittest discover -s src/rv_autoaim/test -v
```

当前结果：**30/30 OK**，覆盖：

- 静止目标：中心误差 <3 cm、速度 <0.08 m/s、半径 <2 cm；
- 匀速平移：速度误差 <0.18 m/s；
- 匀速自转 6 rad/s：ω 误差 <0.30 rad/s，换板中心无 >6 cm 跳变；
- 平移 + 自转；
- 正弦变速小陀螺 ±7 rad/s @0.8 Hz：ω RMSE <1.6 rad/s；
- 单帧 1.5 m 野值：拒收且速度不被清零；
- 目标 ID 切换：同一候选 ID 连续 2 帧确认；候选改变/缺测会清零，交替 ID 不误切换；
- 候选 ID 未确认时 `lost_sec` 超时会 reset，不保留旧目标；
- 角速度初值：短缺口用累计时间、长缺口禁用、门限拒收不提交；
- 大 `state_age` 由求解器限幅，不会在节点侧回退为 0；
- 开火门控使用出膛时刻云台角预测（`pipeline_latency`），不使用命中时刻；
- 当前帧缺测时 `measurement_updated=False` 强制停火并清零连续窗口；
- 换板 ±45° 边界用所选板号的预测 yaw 计算残差；
- `reset_fire_readiness()` 只清连续许可计数，不清选板/小陀螺迟滞；
- 0.2 s 遮挡：滑行后恢复；
- NaN 观测：按丢帧处理；
- 各向异性 R：径向方差 >4× 切向方差；
- EKF/KF 协方差接口、火控 static/spin/CV 三个分支。

> 注意：这些是合成数据，只证明“数学与接口自洽”，**不能替代实车/rm_aim_sim 标定**。

---

## 三、参数整定指南（上车前按顺序做）

1. **相机内参/外参**：`f_px`、`cam_in_gimbal_flu_m`、`muzzle_in_gimbal_flu_m` 必须先标定，
   否则 R 自适应和弹道补偿都会偏。
2. **`r_pixel_sigma_px`**：用静态靶标统计 PnP 角点/深度抖动，取 1σ；不要凭感觉。
3. **`default_radius_m` / `odd_radius_ratio`**：按车型 CAD 或卷尺实测；哨兵 0.25 只是先验。
4. **`q_vel` / `q_vyaw`**：用 `NIS` 日志检查；理想 NIS≈1。当前 `q_vyaw=60` 是从
   正弦变速小陀螺合成测试得到的保守值，实车可用阶跃机动再调。
5. **`pipeline_latency_sec`**：语义已改为“图像就绪→出膛”的命令通路延迟；
   用示波器/高速相机测“串口发出→拨弹出膛”，不要沿用旧 18 ms。
6. **`max_aim_sigma_m` / `max_yaw_sigma_rad`**：先设宽（0.20/0.20）保证能开火，
   再按命中率统计收紧；这两个值直接决定“宁可不打”还是“打了再说”。
7. **`min_fire_interval_sec`**：按热量/弹量预算设；17 mm 哨兵先 0.11 s（≈9 Hz）。

---

## 四、仍未解决 / 下一步路线

### P1：坐标系原点（最高优先级）

当前 `pose_solver` 的 `p_world = R_world_from_gimbal · p_gimbal` 没有叠加云台原点
在世界中的平移，所以“世界系”实际是“以云台为原点、IMU 姿态对齐”的系：

- 自车平移会被 EKF 当成目标反向速度，超前量叠加 `v_self · t_lead`；
- 3v3 跨板共享给 Nano-B 的 `position_world` 也不是赛场固定坐标。

**方案**：从 `map→gimbal_yaw_link` TF 或底盘 odom 取平移，把测量变换到固定 `map`；
或至少在 EKF 输出端减掉自车速度。Nano-A 是否能拿到 Nano-B 的 TF 需要确认网络/话题权限。

### P2：模型升级（CT/CA IMM 或 α 状态）

当前仍是“匀速平移 + 匀角速自转 + 自适应 Q”。对正弦变速小陀螺，合成测试 ω RMSE
约 1.1~1.6 rad/s；真实 2027 哨兵可能更激烈。下一步：

- 方案 A：yaw 状态加角加速度 `α`（11 维），Q 作用在 jerk 上；
- 方案 B：2 模型 IMM（CT 匀角速 / CA 角加速），用新息似然更新模型概率；
- 方案 C：多假设板号（plate index 作为离散隐变量），彻底替代“最近 45°”关联。

### P3：多目标与数据关联

目前全链路仍是单滤波器。3v3 需要按 `target_id` 维护 filter bank（1/3/7），
检测关联用全局最近邻或匈牙利算法，输出统一 `ArmorTarget`。当前只做了“换目标重建 +
预测位置关联”，能防污染但不能同时跟踪三台。

### P4：P3/P4 火控精细化

- 小陀螺“过板时刻”解析预测：`θ(t)=θ0+ωt` 解 `t_cross`，而不是逐帧比 1° 窗口；
- 用 EKF 协方差在线自适应 `hit_window_scale` / 开火门限；
- 弹道模型加入弹速温漂、摩擦轮衰减、枪口零位随温度变化；
- 云台位置环辨识（二阶模型），把 `servo_tau` 从固定 latency 中拆出来。

### P5：仿真与数据闭环

- `sim/rm_aim_sim/rm_aim_sim_bridge.py` 的共享内存读写仍是 `NotImplementedError`，
  必须先按 `protocol.md` 实现，才能做真正的闭环；
- 录制实车/仿真 rosbag，离线回放统计 NEES/NIS、命中率、开火时刻误差；
- CI 增加 `pytest`/`ruff` 与覆盖率，避免以后再出现“参数在 YAML 里但代码没用”的问题。

### P6：部署与性能

- `MultiThreadedExecutor(2)` 已开，但检测仍在图像回调里同步跑；后续可把检测放独立线程池，
  用 `latest-frame` 丢帧策略保实时；
- 纯 NumPy 的 10×10 矩阵开销可忽略，但 PnP 多解 + 先验代价会增加少量耗时，需在 Nano 实测；
- 所有新增参数都有默认值，未更新的旧 YAML 仍可启动；但建议按新模板补齐。

---

## 五、兼容性/迁移注意

1. `RobotSpinEKF.x` 从 9 维变 10 维；外部若直接读 `ekf.x[8]`，现在仍表示 r0，
   但 `ekf.x[9]` 是 r1。请优先用 `radius_even_m/radius_odd_m/mean_radius_m` 属性。
2. `another_r`、`dz_pair` 已删除；仓库内无外部引用。
3. `update()` 新增可选参数 `distance_m`、`reproj_error_px`，旧调用保持兼容。
4. `pipeline_latency_sec` 语义变更：旧值 0.018 含推理，新值只含命令通路；
   若沿用旧 YAML，实际超前会偏大，务必按新模板重标。
5. `KalmanCV3D` 的 `q_pos/q_vel/r_xyz` 现在真正生效；切 CV 模式前请重新整定。
