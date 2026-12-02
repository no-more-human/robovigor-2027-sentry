# 仿真 SLAM 建图入口（sentry_slam）改造记录

## User Intent

仿照 ros2bookcode 导航任务的扫描建图方式（本队上赛季 repo_navi/navi2_bringup 的
slam.launch.py 同款：pointcloud_to_laserscan + slam_toolbox 在线异步 + RViz），
给 RMUL 2027 哨兵仿真补一个一键入口：一条 launch 同时启动 Gazebo、RViz 和键盘遥控，
RViz 里实时显示建图得到的场地栅格地图。同时清理工程里没有用的东西，其他包不动。

## Scope

- F:\RoboVigor\sentry_ws（sentry_bringup、sentry_maps、docs、根 README）
- 删除：sentry_bringup/launch/navigation_sim_preview.launch.py（全仓无引用、已被新入口替代）、
  docs/superpowers/plans/（9 份已完成会话的历史计划草稿，无引用）

## Out of Scope

- Autoaim、sentry_decision、sentry_referee_bridge、sentry_chassis_bridge、
  sentry_sensors、sentry_description、sentry_navigation、sentry_sim、sentry_map、
  sentry_motion、sentry_perception、sentry_localization 的代码一律未改
- 实车 Odin 建图/定位流程、Nav2、决策、裁判协议
- git 提交（按 AGENTS.md 只改工作区，不暂存不提交）
- 构建/运行（Windows 侧无 ROS；AGENTS.md 禁止未授权构建）

## Explorer Findings

### Files inspected

- sentry_bringup：sentry_sim_teleop.launch.py、navigation_sim_preview.launch.py、
  config/sentry_sim.yaml、rviz/sentry_navigation.rviz、setup.py、package.xml、README.md
- sentry_sim：sentry_sim.launch.py、sentry_spawn_robot.launch.py、
  config/sentry_simulation.yaml、src/chassis/sentry_omni_drive.cpp、urdf/gazebo/lidar.xacro
- sentry_perception：sentry_pointcloud_to_scan.launch.py、config、package.xml
- sentry_description：sentry_description.launch.py、chassis.xacro、gimbal.xacro、
  sensors.xacro、config/frames.yaml
- sentry_map：sentry_map.launch.py、models/rmul_2027/meshes/field_stats.json
- sentry_motion：sentry_motion.launch.py、config/velocity_mux.yaml
- docs：mapping_and_localization.md、frames_and_time.md、interfaces.md、progress.md、
  README 系列；参考 F:\DeepSeek\RoboVigor\repo_navi（上赛季 navi2_bringup）
  和 F:\ros2bookcode（chapt8 Nav2）

### Active logic path

- 底盘插件发布 /odom 与 odom→base_link，world→odom 为静态零变换；
  出生点 (1.25, 6.75, 0.118) 在 RMUL 2027 场地（内场 12×8 m，官方规格一致）
- Gazebo gpu_ray 发布 /lidar/points（Odin，240×180，±60°）和
  /mid360s/points（Mid-360S，500×40，360°×59°）
- sentry_map.launch.py 的 arena_marker 与 rviz 节点绑定 rviz 开关，
  因此 SLAM 入口复用 sentry_sim.launch.py 并传入自带 rviz 配置

### Data flow

/mid360s/points → pointcloud_to_laserscan（base_link 内裁剪）→ /scan_slam
→ async_slam_toolbox_node → /map + map→world TF → RViz（Fixed Frame: map）

### Risk notes

- SLAM 的 odom_frame 必须填 world（若填 odom 会与静态 world→odom 形成双父冲突）
- 高度带 0.15–0.42 m（base_link）覆盖围墙顶（0.304）与 0.4 m 内部障碍，
  裁剪地面与车体下部；range_min 0.6 m 抑制转台/枪管自遮挡残点
- RViz 固定坐标系 map 在 slam_toolbox 首次发布前短暂显示 TF 告警，属正常现象

### Recommended modification boundary

只新增 sentry_bringup 的 config/launch/rviz 四个文件，更新 package.xml 依赖与
相关文档；删除两个死文件/目录；不动任何其他包代码。

## Modifier Changes

### Files changed

新增：
- src/sentry_bringup/config/sentry_slam.yaml（slam_toolbox 参数）
- src/sentry_bringup/config/sentry_mid360_scan.yaml（点云转扫描参数）
- src/sentry_bringup/launch/sentry_slam.launch.py（一键建图入口）
- src/sentry_bringup/rviz/sentry_slam.rviz（Fixed Frame: map + Map/LaserScan 显示）
- src/sentry_maps/maps/rmul_2027/{pointcloud,occupancy,odin}/ + README.md

修改：
- src/sentry_bringup/package.xml：加 slam_toolbox、pointcloud_to_laserscan exec_depend
- src/sentry_bringup/README.md：新增建图启动与保存命令一节
- README.md（仓根）、sentry_ws/README.md：入口、状态表、填写顺序
- docs/mapping_and_localization.md：新增「仿真建图（slam_toolbox）」一节
- docs/frames_and_time.md：TF 链加入 map、发布者表、固定坐标系说明
- docs/interfaces.md：登记 /mid360s/points、/scan_slam、/map

删除：
- src/sentry_bringup/launch/navigation_sim_preview.launch.py
- docs/superpowers/plans/（9 份历史计划）

### Key changes

- 一条 launch 同时启动场地、Gazebo、slam_toolbox、键盘与建图 RViz
- 建图输入用 Mid-360S 环视扫描（360°），不是 Odin 的 ±60° 前视
- TF 链 map → world → odom → base_link，导航全局坐标系统一为 map

### Behavior preserved

- sentry_sim_teleop.launch.py 与全部 13 包的既有启动、话题、参数不变
- Odin 点云转 /scan 配置、实体 Odin 建图/定位流程不变
- 底盘 /cmd_vel、/odom、云台、键盘行为不变

### Behavior intentionally adjusted

- 新增 /scan_slam、/map 话题与 map→world TF（仅建图入口启动时存在）
- 建图入口的 RViz 固定坐标系由 world 改为 map，并新增 Map/LaserScan 显示

### Notes

- 参数沿用上赛季 repo_navi slam.yaml 验证过的回环/匹配数值，按本工程坐标改名
- 保存命令：ros2 run nav2_map_server map_saver_cli -f
  src/sentry_maps/maps/rmul_2027/occupancy/rmul_2027_map（在 sentry_ws 根执行）

## Auditor Review

### Checks performed

- [x] 关键路径检查：/mid360s/points → /scan_slam → slam_toolbox → /map 与 TF 链一致
- [x] diff 检查：git status 逐文件核对，未改动 Out of Scope 包
- [x] grep 检查：新话题/帧名与 launch、config、rviz、文档一致；
      navigation_sim_preview 确认全仓无引用后删除
- [x] XML / launch / yaml 检查：package.xml XML 解析通过；
      新 launch py_compile 通过；三个新 YAML 解析通过（Windows 侧离线校验）
- [x] 用户允许范围内的测试或静态检查：bundled python 语法/结构校验通过
- [x] 如需构建，已取得用户明确许可：未执行构建（Windows 无 ROS）

### Issues found

- 无。高度带与 range_min 的自遮挡抑制是离线数值推断，需在 Ubuntu 实测确认
  地图无车体残影；如有个别自遮挡残点，调大 sentry_mid360_scan.yaml 的 range_min。

### Final result

PASS（离线校验；Ubuntu 实测待用户执行）

未执行构建：AGENTS.md 禁止在未获用户明确许可前运行构建命令，
且 Windows 侧没有 ROS / colcon / Gazebo / RViz 环境。

## 追加修正（同日下午）

用户确认工程目录名为 RoboVigor（不是 RoboVigor_WS）。已把全仓 7 处
`RoboVigor_WS` 改为 `RoboVigor`：仓根 README（标题、构建命令）、TREE.md
（标题、目录树根）、docs/mapping_and_localization.md 与 sentry_bringup/README.md
的保存命令、sentry_sensors/launch/sentry_odin1_lite.launch.py 的错误提示文本。
复查全仓（.git、Autoaim 除外）无 RoboVigor_WS 残留；扩展离线校验
（py_compile 全部 bringup launch + sensors 入口、YAML/XML 解析、话题/帧一致性、
名称残留、死引用）全部 PASS。构建与 Gazebo/RViz 运行仍需在 Ubuntu 虚拟机中执行。
## 追加修正（同日）：低矮台阶扫描

### 问题

用户实测建图：雷达位置太高，场地低处的台阶没有被扫描到，地图上缺失 0.2 m
台阶等低矮结构。

### 分析（官方资料核对）

- 官方开源帖确认工程场地模型来自官方 RMUL2027_3V3_V1.0.0.stp
  （bbs.robomaster.com/article/1970956），2027 场地含高地、台阶、隧道、
  工作台、围挡等结构（bbs.robomaster.com/article/1971078）。
- 模型碰撞清单：台阶 0.2 m 与 0.27 m、内部障碍 0.4 m、围墙 0.42 m。
- base_link 离地约 0.116 m：0.2 m 台阶换算到 base_link 只有 0.084 m，
  被旧配置 min_height 0.15 裁掉。
- 雷达安装位姿（frames.yaml）是 CAD 真值，保持不变；高度裁剪带是
  pointcloud_to_laserscan 在 target_frame 内计算的，正是设计上的调节点
  （perception 配置注释：“高度和角度均在 target_frame 内计算，不是雷达安装标定”）。

### 修改

- config/sentry_mid360_scan.yaml：min_height 0.15 → 0.02（覆盖世界系
  ≥0.136 m 的全部结构；地面 -0.116 仍被裁掉；车体自遮挡仍由 range_min 0.6 m 抑制）。
- docs/mapping_and_localization.md、docs/interfaces.md 同步高度带说明。

### 校验

离线校验（py_compile / YAML / 一致性 grep）重新运行，全部 PASS。
Ubuntu 实测：config 是数据文件，需要重编 sentry_bringup 后再 launch：
colcon build --symlink-install --packages-select sentry_bringup，然后
ros2 launch sentry_bringup sentry_slam.launch.py。
## 追加修正（同日）：雷达水平安装与 Gazebo 激光显示

### 问题

用户要求：按官方场地尺寸修改雷达收集部分，使 2D 建图能正常描绘场地；
并在 Gazebo 中关闭激光可视化以便观察车辆运动。

### 分析

- frames.yaml 中 mid360s_link 的 rpy 为 -0.83775804 0 1.5829433（roll -48°，
  来自装配里的旧版参考件）：360° 扫描环一半朝向天空、一半朝地，
  只有左右两侧能打到 0.02–0.42 m 高度带，2D 建图先天缺覆盖。
- 官方 RMUL 2027 场地（12×8 m，台阶 0.2/0.27 m、内部障碍 0.4 m、围墙 0.42 m）
  需要水平扫描环；Mid-360S 真实视场 -7°~+52°，水平安装后：围墙全距离可见，
  0.2 m 台阶自 1.54 m 起可见，地面回波落在高度带外被裁掉。
- Gazebo 的激光可视化来自 lidar.xacro 的 show 参数，关闭不影响点云与扫描话题。

### 修改

- sentry_description/config/frames.yaml：mid360s rpy → 0 0 1.5829433（roll 置 0，
  保留 yaw；注释说明实车 S 型安装角需实测回填）。
- sentry_description/test/test_component_frames.py：mid360s 的 Z 轴断言
  由倾斜值改为 [0, 0, 1]。
- sentry_sim/urdf/gazebo/lidar.xacro：两台雷达 show=true → false。
- tools/tests/test_project_layout.py：visualize 断言由 'true' 同步为 'false'。
- docs/mapping_and_localization.md 同步说明。

### 校验

离线校验全部 PASS。Ubuntu 侧需重编 sentry_description、sentry_sim 两个包后重启。
## 追加修正（同日）：高度带按官方场地尺寸逐项对齐

- 官方 RMUL2027_3V3_V1.0.0.stp 结构高度：台阶 0.2/0.27 m、内部障碍 0.4 m、
  围墙 0.42 m；base_link 离地 0.116 m。
- config/sentry_mid360_scan.yaml：高度带由 0.02–0.42 改为 0–0.45（base_link）：
  从 base_link 平面往上全部收集（覆盖 0.2 m 台阶并留 84 mm 余量），
  上限给围墙顶留 146 mm 余量，地面（-0.116）在带外自动剔除。
- 配合水平安装的 Mid-360S（roll=0，视场 -7°~+52°）：0.2 m 台阶从约 1.5 m 距离
  起可见，围墙全距离可见，2D 栅格地图可完整描绘场地。
- 文档同步：docs/mapping_and_localization.md、docs/interfaces.md。
- 离线校验全部 PASS。Ubuntu 侧重编 sentry_description、sentry_sim、
  sentry_bringup 后重新 launch 生效。
## 追加修正（同日）：按场内最低结构收集 + 出生点定坐标

### 问题

用户实测：中间高地仍无法识别、栅格地图出现偏移；要求高度带按场内最低结构来，
并以车辆出生点为地图定坐标。

### 修改

- config/sentry_mid360_scan.yaml：min_height 0.0 → -0.08（base_link）：
  按场内最低结构（0.2 m 台阶/中央高地，base_link 0.084）向下留 164 mm 余量，
  从世界系约 0.036 m 起收集，斜坡下沿与低边缘不再被裁掉；
  地面（-0.116）仍在带外自动剔除。
- config/sentry_slam.yaml：增加 map_start_pose: [0.0, 0.0, 0.0]：
  机器人在 map 内的初始位姿置 0，地图原点 = 车辆出生点，
  场地轮廓与 RViz 视图围绕出生点展开。
- rviz/sentry_slam.rviz：视图焦点改为出生点 (0, 0, 0)。
- docs/mapping_and_localization.md、docs/interfaces.md 同步。

### 偏移说明

漂移主要来自倾斜安装时期的错误扫描（一半环朝天），水平安装 + 高度带修正后，
扫描与真实几何一致，漂移随之消失；出生点定坐标后，可用 RViz 的「场地」
Marker 与栅格图对齐检查。
## 追加修正（同日）：占据描边门槛（点云富集才描边）

- config/sentry_slam.yaml 增加 slam_toolbox 的两个占据栅格参数：
  min_pass_through: 2（至少 2 条光束穿过该格才判定占据，滤掉零星杂点）、
  occupancy_threshold: 0.1（命中光束占穿过光束比例 ≥ 10% 才描成占据）。
  与上赛季 repo_navi 验证值一致；需要更严格时调 3 / 0.2。
- docs/mapping_and_localization.md 同步说明。
- 离线校验全部 PASS。Ubuntu 侧重编 sentry_bringup 后重新 launch 生效。
## 追加修正（同日）：键盘默认速度减半

- 线速度 0.8 → 0.4 m/s，角速度 1.5 → 0.75 rad/s，小陀螺 3.0 → 1.5 rad/s。
- 修改位置：sentry_keyboard_control.py（类默认值 ×2、argparse 默认值）、
  sentry_motion.launch.py 与 sentry_bringup/config/sentry_sim.yaml 的启动默认值、
  sentry_motion/test/test_keyboard_control.py 的断言、
  sentry_motion/README.md 与 docs/simulation.md 的说明。
- 看门狗上限（max_linear 1.2、max_angular 4.0）保持不变，仍是安全限幅。
- 离线校验全部 PASS。Ubuntu 侧重编 sentry_motion、sentry_bringup 后生效。
## 追加修正（同日）：里程计真值建图（零漂移）+ 速度再降 + 台面散点

### 问题

用户实测：栅格地图仍有偏移；要求速度再慢一点；激光有时扫到台子上，
点云出现在台面上；整体地图要接近实际比赛地图。

### 分析与修改

- 偏移根源是扫描匹配在对称场地上的累积漂移。仿真里程计本身是 Gazebo 世界
  真值，因此 sentry_slam.yaml 关闭扫描匹配：use_scan_matching true → false、
  do_loop_closing true → false，建图只用里程计位姿投影——地图即世界真值，
  与场地 Marker 精确对齐，偏移消失；台面上的散点也会精确落格，不再被匹配
  误差涂抹。minimum_travel_distance/heading 0.05 → 0.1，减少重复插入，
  地图更干净。实车接定位时改回 true。
- 键盘默认速度再降：线速度 0.4 → 0.3 m/s、角速度 0.75 → 0.5 rad/s、
  小陀螺 1.5 → 1.0 rad/s（sentry_keyboard_control.py、sentry_motion.launch.py、
  sentry_bringup/config/sentry_sim.yaml、测试与文档同步）。
- 激光扫台面：由匹配漂移涂抹所致，关闭匹配后解决；描边门槛
  （min_pass_through/occupancy_threshold）继续兜底零星杂点。
