# `sentry_localization` —— 激光惯性里程计与开局重定位包

- **运行位置**：Nano-B (`192.168.10.2`)。
- **核心文件**：`config/point_lio_mid360.yaml`（Mid-360S 里程计配置）、`sentry_localization/relocalizer_node.py`（启动区重定位）、`odin_map_client.py`（迁移保留的 Odin 原生地图工具）。

## 代码要求与目的
仅使用拥有 360° 全景视野的 **Livox Mid-360S** 跑 `Point-LIO` 输出连续无跳变的 `odom -> base_footprint`，并由重定位节点在开局启动区对齐先验赛场地图输出稳定的 `map -> odom`。

## 里程计和重定位状态

使用 `nano_b_sentry.launch.py` 时，默认由 Point-LIO 提供里程计变换。显式设置 `use_point_lio:=false` 后，底盘桥使用轮速反馈发布 `odom → base_footprint`。此时不要同时启动其他发布该变换的节点。Point-LIO 运行中失效不会自动切换来源。

重定位节点通过 `/localization/status` 报告状态。首次配准通过后发布 `CONVERGED`，并开始广播 `map → odom`。后续配准质量不达标、平面修正超过 `recheck_jump_m`（默认 0.25 m）、复检时缺失里程计 TF，或超过两个复检周期（默认 10 s）没有完成复检，都会报告 `FAILED` 并暂停广播。上次结果仅用作下一次配准的初值。配准通过后恢复广播。暂停广播不会清空其他节点的 TF 缓存。

独立启动 `localization.launch.py use_point_lio:=false` 时，默认使用外部 `odom → base_footprint` TF，无需底盘桥话题。使用本仓库底盘桥时，独立启动需加 `wheel_odom:=true` 以启用重启保护。Nano-B 总启动已自动配置；Point-LIO 和仿真时钟模式不启用该保护。

底盘桥轮速模式要求 `/chassis/odom` 只有一个发布者，里程计 TF 不超过 0.5 s。底盘桥开启轮速 TF 时会同步发布 `/chassis/odom_epoch`（`UInt64MultiArray`，依次为 TF 时间戳 ns、启动标识及里程计发布者 GID 的各字节）。首次定位和复检都按时间戳匹配，并核对 GID；对应标识晚到时立即重试。旧版两字段消息无法验证来源，底盘桥和定位节点需一起更新。若底盘桥短时重启，发布者 GID 与启动标识均改变且新里程计接近原点，节点会清空旧点云，用上次可信的地图位姿作为新里程计原点的初值。两批独立的新点云需连续通过配准，且算出的 `map → odom` 相差不超过 5 cm、5°，才恢复广播。从最后可信样本起，两个复检周期内（默认 10 s）才接纳新底盘桥。已接纳的来源可复核到原窗口结束或首次接纳后一个复检周期（默认 5 s），取较晚者。连续重启不会刷新期限。强制终止旧进程后，DDS 可能暂时仍报告两个发布者。必须在接纳窗口内确认只有一个发布者并通过来源检查，仅收到新里程计消息不足以触发恢复。超期仍未通过复核，或停机期间车辆明显移动时，不能依赖自动恢复，需在已知起始位姿重新初始化。

轮速恢复期间，定位节点从 `sentry_perception/config/perception_filter.yaml` 读取 `max_pair_dt`（默认 60 ms）。融合时间戳与新里程计首个有效样本、随后与上一帧已接收点云的间隔都必须严格大于此值，跨批次也不重置。该判断依赖雷达和底盘时钟同步，且融合节点使用同一配对上限和最新输入时间戳。调整配对上限时需同步更新配置并重启两节点。

## 现有问题与队员改进方向（请自行思考实现）
1. **对称场地开局错位**：2027 RMUL `12m × 8m` 场地呈中心对称，当前 `relocalizer_node.py` 仅使用 2D 边界点做点到点 ICP，若上场时车头摆放歪斜较大易收敛到错误局部解；实车扫出 `.pcd` 三维点云地图后，思考如何接入 3D GICP（见 `third_party.repos`）利用三维高地结构提高重定位鲁棒性。
2. **大 Yaw 旋转下的 Point-LIO 外参**：由于 Mid-360S 固连在大 Yaw 转台上，当大 Yaw 转动而底盘同时平移时，Point-LIO 输出的里程计位于雷达/IMU 系，思考如何与大 Yaw 编码器准确变换回底盘 `base_footprint` 系。
