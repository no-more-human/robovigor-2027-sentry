# Gazebo 三轴巡航与 Nav2

在加载 ROS 2 环境的工程根目录，关闭旧仿真后运行

```bash
colcon build --packages-up-to sentry_sim --symlink-install
source install/setup.bash
ros2 launch sentry_sim sentry_sim_navigation.launch.py
```

此入口启动 Gazebo 和 Nav2 RViz。等待地图、定位和 Nav2 就绪，在可通行区域用 Nav2 Goal 按住并拖动设置朝向。等待、行驶和到点阶段均自动摆头，无需裁判、目标或额外启动参数。/estop 为真时云台进入阻尼模式。若插件报告卡滞或角度异常，排查后重置仿真。

## 动作

[摇摇晃晃](https://www.bilibili.com/video/BV1naCuzsERh) 的参考轨迹包括大 Yaw 连续转动、小 Yaw 慢扫快回以及 Pitch 上下扫描。底盘由 Nav2 控制，不叠加视频中的变速自旋。大 Yaw 相对仿真世界平均 90°/s，快回时短暂减速，小 Yaw ±10°，正向 1.21 s，回程 0.29 s。Pitch ±15°，周期 1.14 s。扫描相位不依赖底盘转向。/joint_states 发布实测关节角。双雷达跟随大 Yaw，前相机跟随 Pitch。

只在仿真运行时创建 Pitch。其角度、惯量及力矩是试验参数。已知 CAD 接触问题仍存在，可能出现局部穿模，不可据此设置硬件参数。原始 URDF 和原网格保持不变。仅需旧版固定演示时使用 ros2 launch sentry_sim sentry_sim.launch.py fixed_scan:=true。

## CAD 对照

原总装由 tools/cad_import 的哈希校验。源文件与原 URDF、DAE 均保持原样。开启后在内存中替换上装显示网格，按总装显示缓存分为转台 154 件、小 Yaw 74 件、Pitch 115 件。独立上装 DAE 复用普通版转台的深灰材质，光照和表面法线仍可能影响明暗。轴连接板 RV-23-P-30511 归入小 Yaw，C620 与传动铝件归入 Pitch，均为依据装配位置做的推断，需机械组确认。Pitch 支撑中心在底盘系 z=282 mm，小 Yaw 轴原点 z=196 mm，差值 86 mm。移动仿真已拆出独立 Pitch，固定演示仍保持刚性连接。

用 trimesh 和 python-fcl 检查三组之间及两颗雷达与活动件的三角面接触，零位 18 对。小 Yaw 在 −12° 至 +12° 每 0.5° 的 49 个采样未新增接触对。−20° 时小 yaw 限位打印件与连接铝件新增接触。Pitch 绕估计轴正负 0.25° 均新增荧光充能打印件与杯头螺钉接触，负向另有上滑口衔接件与软限位顶针座接触。应先核实滑动配合、零位和随动零件，再考虑实车运动。没有用删除零件的方式规避接触。

检测不区分贴合与穿透，无法排除原接触对加深、采样间干涉、线缆、底盘与转台干涉。原 DAE 底盘与原转台在零位已有交面。此次未建立上装物理碰撞体。仿真控制参数不是实测值，不能作为无穿模或安全证明。
