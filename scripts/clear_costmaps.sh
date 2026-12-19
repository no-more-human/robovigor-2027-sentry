#!/usr/bin/env bash
# 清空两张代价图（换障碍物 / 重新摆场后跑一次）
#
# 为什么需要：Nav2 的代价图是"记忆"，格子只会在两种情况下被删掉——
#   ① 有激光射线重新扫过这个格子（且射线在 raytrace_max_range 内）；
#   ② 局部代价图把它滚出窗口（8 m 窗口，半径 4 m）。
# 所以你把方块挪走、车又不动的时候，旧的格子会一直留在图上。
#
# 用法：bash scripts/clear_costmaps.sh
set -e
echo "清除局部代价图..."
ros2 service call /local_costmap/clear_entirely_local_costmap nav2_msgs/srv/ClearEntireCostmap "{}"
echo "清除全局代价图..."
ros2 service call /global_costmap/clear_entirely_global_costmap nav2_msgs/srv/ClearEntireCostmap "{}"
echo "完成。RViz 里 1~2 个代价图刷新周期后旧障碍物应消失。"
