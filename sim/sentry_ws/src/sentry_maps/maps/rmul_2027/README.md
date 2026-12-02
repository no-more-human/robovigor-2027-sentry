# RMUL 2027 场地地图

官方战场尺寸 12 m × 8 m（含围墙的场地模型 12.6 m × 8.6 m），
场地模型与碰撞来自官方开源 STEP，见 sentry_map/models/rmul_2027。

| 子目录 | 内容 |
| --- | --- |
| pointcloud | 生成或录包得到的 PCD 点云地图 |
| occupancy | 验证过的 Nav2 YAML/PGM 栅格地图 |
| odin | Odin1 Lite 设备原生 BIN 地图 |

## 仿真建图保存到这里

先启动建图入口（sentry_bringup）：

```bash
ros2 launch sentry_bringup sentry_slam.launch.py
```

遥控小车跑完整片场地后，在 sentry_ws 根目录的另一个终端保存：

```bash
ros2 run nav2_map_server map_saver_cli -f src/sentry_maps/maps/rmul_2027/occupancy/rmul_2027_map
```

生成 rmul_2027_map.pgm 与 rmul_2027_map.yaml，供后续 Nav2 定位使用。
