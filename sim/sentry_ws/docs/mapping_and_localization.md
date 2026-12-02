# 建图与定位

目前有 Odin1 Lite 厂家驱动启动文件和地图服务客户端，完整 SLAM、机器人定位融合还没接入。Gazebo 场地放在 `sentry_map`，建图结果放在 `sentry_maps`，目前地图目录为空。

## 仿真建图（slam_toolbox）

```bash
ros2 launch sentry_bringup sentry_slam.launch.py
```

入口在 sentry_bringup：Gazebo 场地与机器人照常启动，另外把 Mid-360S 环视点云转成
`/scan_slam`（`config/sentry_mid360_scan.yaml`），交给 `slam_toolbox` 在线异步建图
（`config/sentry_slam.yaml`）。RViz 用 `rviz/sentry_slam.rviz`，固定坐标系为 map，
「实时栅格地图」随小车移动逐帧更新。

- TF 链 `map → world → odom → base_link`：world 与 odom 重合，SLAM 只发布 `map → world`。
- 仿真建图使用里程计真值（`use_scan_matching: false`）：地图 = 世界真值投影，
  与 RViz 的「场地」Marker 精确对齐、无漂移；平台台面散点精确落格。
  实车接定位时把该参数改回 true。
- 地图原点 = 车辆出生点：`map_start_pose: [0, 0, 0]` 让出生点成为 map 原点，
  场地轮廓与 RViz 视图围绕出生点展开。
- 扫描在 base_link 内裁剪：高度带 -0.08–0.45 m，按官方 RMUL2027 STEP 的场地结构对齐
  （0.2/0.27 m 台阶与中央高地 → base_link 0.084/0.154、0.4 m 障碍 → 0.284、
  围墙顶 → 0.304；min 向下留 164 mm，斜坡下沿一起入图），地面（-0.116）在带外
  自动剔除；距离 0.6–15 m；裁剪参数与建图参数保持一致。
- Mid-360S 仿真按水平安装（`sentry_description/config/frames.yaml` 的 roll 置 0；
  旧版参考件的 -48° 倾角会让半个扫描环朝向天空）。Gazebo 内关闭了激光可视化
  （`sentry_sim/urdf/gazebo/lidar.xacro` 的 show=false），RViz 仍显示扫描与点云。
- 依赖 `ros-humble-slam-toolbox`、`ros-humble-pointcloud-to-laserscan`。
- 描边门槛：`min_pass_through: 2`、`occupancy_threshold: 0.1`——只有光束证据
  足够富集的格子才会被画成障碍，零星杂散点不会进图；觉得太松可调到 3 / 0.2。

地图满意后保存（生成 PGM + YAML，供 Nav2 使用）：

```bash
# 从 2027 仓库根目录执行
cd sim/sentry_ws
ros2 run nav2_map_server map_saver_cli -f src/sentry_maps/maps/rmul_2027/occupancy/rmul_2027_map
```

保存结果整理到 `sentry_maps/maps/rmul_2027/occupancy/`；设备原生地图走下面的 Odin 流程。
后续定位（加载该 PGM/YAML 做 AMCL 或 scan matching）在 `sentry_localization` 接。

## 已有代码

- `sentry_sensors/launch/sentry_odin1_lite.launch.py` 调用厂家驱动，默认保留原始坐标，关闭扫描转换。
- `sentry_localization/src/sentry_localization/mapping/sentry_odin_control.py` 提供 normal、slam、save、relocate、remap、export 操作。
- 重定位和 ReMap 先切换模式，再加载已有 `.bin` 地图。服务失败或超时后停止后续步骤。
- 点云转扫描可选择输入话题和 target_frame，实体入口使用非仿真时钟。

建图算法由厂家提供。运行前需要安装与固件匹配的 ROS Driver 和 `manifold-lc-sdk` 算法 deb，并加载厂家驱动与本工作空间环境。

## 使用命令

先启动实体雷达：

```bash
ros2 launch sentry_sensors sentry_odin1_lite.launch.py
```

在驱动主机的另一个终端操作：

```bash
# 开始建图，然后移动设备采集场景
ros2 run sentry_localization sentry_odin_control slam
# 保存不会自动停止建图
ros2 run sentry_localization sentry_odin_control save --path /tmp/odin_map.bin
ros2 run sentry_localization sentry_odin_control normal
# 以下两种按需要选择：重定位，或在已有地图上增量建图
ros2 run sentry_localization sentry_odin_control relocate --path /tmp/odin_map.bin
ros2 run sentry_localization sentry_odin_control remap --path /tmp/odin_map.bin
```

地图路径属于驱动主机。输入文件和输出目录需要提前准备；上面的 `/tmp` 仅供调试，正式结果整理到 `sentry_maps/maps/rmul_2027/odin/`。

默认服务前缀为 `/manifold/device0`，索引不同时用 `--prefix` 指定。客户端默认每次等待和响应超时 30 秒，可用 `--timeout` 调整。超时后先检查设备状态再重试，服务响应成功后继续观察位姿与定位收敛。导出服务沿用厂家拼写 `exploy_map`，文件格式由算法插件决定。

## 后续工作

`sentry_maps` 已建包，但还没有 Nav2 的 YAML/PGM 地图、定位点云或设备 BIN 地图。三维场地网格和 Odin 二进制地图不能直接交给 Nav2 栅格地图服务。

接实机时先测量雷达到机器人的安装变换，检查厂家与机器人 TF、时间同步和实际云台关节状态，再开启扫描转换并调整高度和角度裁剪。还需要实现定位数据适配、地图匹配和 `map → odom`。旧仿真使用的 `world` 也要在这一步与导航 `map` 统一，厂家地图坐标不能直接假定与它重合。

接口见 [interfaces.md](interfaces.md)，坐标约定见 [frames_and_time.md](frames_and_time.md)。厂家流程参考 [Odin 建图与重定位接口](https://manifoldtechltd.github.io/wiki/odin_series/odin1lite/6.%20map%20and%20relocalizaiton%20api.html)。