#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：2027 RMUL 3V3 赛场静态栅格地图与三大规则禁区 Keepout 掩码自动生成工具 (generate_rmul2027_maps.py)
运行平台：PC 开发端 / 赛前实车建图后快速打掩码工具
2027 赛场几何与硬性封锁规则（《RMUL 2027 比赛规则手册》3.2、R45）：
  赛场净尺寸 12.0m × 8.0m (世界坐标 X: 0.0~12.0m, Y: 0.0~8.0m)，本车全向轮确定【只走平地，不爬坡】：
  1. 【封锁区 ①：敌方补给禁区 (2.5m × 2.0m + 0.20m 安全外扩)】
     - 红方哨兵封锁右下蓝方补给区：[9.30, 12.05] × [-0.05, 2.20]（入内 >3s 黄牌断电 2s + 扣 60HP！）
     - 蓝方哨兵封锁左上红方补给区：[-0.05, 2.70] × [5.80, 8.05]
  2. 【封锁区 ②：两侧净高仅 250mm/270mm 的矮隧道口与内部】
     - 左上矮隧道 (中心 3.525, 7.475)：封锁 [3.05, 4.00] × [6.80, 8.05]（哨兵高 >400mm 必撞卡死！）
     - 右下矮隧道 (中心 8.525, 0.575)：封锁 [8.05, 9.00] × [-0.05, 1.25]
  3. 【封锁区 ③：两侧 200mm 高地台面与连接斜坡口】
     - 左侧高地及斜坡区：封锁 [2.35, 4.65] × [2.85, 8.00]
     - 右侧高地及斜坡区：封锁 [7.35, 9.65] × [0.00, 5.15]
  中央控制区 (3.0m × 3.0m, [4.5, 7.5] × [2.5, 5.5]) 及平地主通道保持 100% 畅通 (PGM 白色 254)！
================================================================================
"""
import argparse
from pathlib import Path
from typing import List, Tuple
import xml.etree.ElementTree as ET

import numpy as np


# 地图外框留白 0.60m，完整包裹场外围挡墙
ORIGIN_X = -0.60
ORIGIN_Y = -0.60
ARENA_W_M = 13.20   # [-0.60, +12.60]
ARENA_H_M = 9.20    # [-0.60, +8.60]
RES_M = 0.02        # 2cm 高精度栅格 -> 660 x 460 px


def world_box_to_pixels(
    xmin: float, xmax: float, ymin: float, ymax: float, width_px: int, height_px: int
) -> Tuple[int, int, int, int]:
    """将世界系米制矩形 [xmin, xmax] x [ymin, ymax] 转为 PGM 图像行列索引 (PGM 原点在左上角)。"""
    u0 = max(0, min(width_px, int(round((xmin - ORIGIN_X) / RES_M))))
    u1 = max(0, min(width_px, int(round((xmax - ORIGIN_X) / RES_M))))
    # PGM 行号 v=0 对应世界系最高 Y (ORIGIN_Y + ARENA_H_M)
    v0 = max(0, min(height_px, height_px - int(round((ymax - ORIGIN_Y) / RES_M))))
    v1 = max(0, min(height_px, height_px - int(round((ymin - ORIGIN_Y) / RES_M))))
    return min(u0, u1), max(u0, u1), min(v0, v1), max(v0, v1)


def fill_world_box(grid: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float, val: int) -> None:
    h_px, w_px = grid.shape
    u0, u1, v0, v1 = world_box_to_pixels(xmin, xmax, ymin, ymax, w_px, h_px)
    grid[v0:v1, u0:u1] = val


def write_pgm_and_yaml(
    grid: np.ndarray,
    pgm_path: Path,
    yaml_path: Path,
    mode_str: str = "trinary",
    occupied_thresh: float = 0.65,
    free_thresh: float = 0.196,
) -> None:
    pgm_path.parent.mkdir(parents=True, exist_ok=True)
    h_px, w_px = grid.shape
    header = f"P5\n{w_px} {h_px}\n255\n".encode("ascii")
    pgm_path.write_bytes(header + np.ascontiguousarray(grid, dtype=np.uint8).tobytes())

    yaml_text = (
        f"image: {pgm_path.name}\n"
        f"mode: {mode_str}\n"
        f"resolution: {RES_M:.4f}\n"
        f"origin: [{ORIGIN_X:.3f}, {ORIGIN_Y:.3f}, 0.0]\n"
        f"negate: 0\n"
        f"occupied_thresh: {occupied_thresh}\n"
        f"free_thresh: {free_thresh}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")


def parse_sdf_wall_boxes(sdf_path: Path) -> List[Tuple[float, float, float, float]]:
    """从 2027 赛场 Gazebo model.sdf 中提取所有高度 >= 0.35m 的垂直围挡与平地高掩体。"""
    boxes: List[Tuple[float, float, float, float]] = []
    if not sdf_path.is_file():
        # 若 SDF 不存在，使用保底四周边墙
        return [
            (-0.10, 12.10, -0.10, 0.05),
            (-0.10, 12.10, 7.95, 8.10),
            (-0.10, 0.05, 0.0, 8.0),
            (11.95, 12.10, 0.0, 8.0),
        ]

    root = ET.parse(sdf_path).getroot()
    for col in root.findall(".//collision"):
        pose_el = col.find("pose")
        size_el = col.find("geometry/box/size")
        if pose_el is None or size_el is None:
            continue
        px, py, pz, *_ = [float(v) for v in pose_el.text.split()]
        sx, sy, sz = [float(v) for v in size_el.text.split()]
        # 跳过地面底板 (c00_h0.00)；提取实心高墙与立柱 (高度 > 0.30m)
        if pz < 0.0 or sz < 0.30:
            continue
        boxes.append((px - 0.5 * sx, px + 0.5 * sx, py - 0.5 * sy, py + 0.5 * sy))
    return boxes


def build_maps(workspace_root: Path) -> None:
    w_px = int(round(ARENA_W_M / RES_M))
    h_px = int(round(ARENA_H_M / RES_M))

    sdf_path = workspace_root / "src/sentry_sim/worlds/models/rmul_2027/model.sdf"
    maps_root = workspace_root / "src/sentry_navigation/maps/rmul_2027"

    # 1. 生成静态栅格地图 occupancy/rmul_2027.pgm (未知=205, 自由=254, 障碍=0)
    occ_grid = np.full((h_px, w_px), 205, dtype=np.uint8)
    fill_world_box(occ_grid, 0.0, 12.0, 0.0, 8.0, 254)
    for xmin, xmax, ymin, ymax in parse_sdf_wall_boxes(sdf_path):
        fill_world_box(occ_grid, xmin, xmax, ymin, ymax, 0)

    write_pgm_and_yaml(
        occ_grid,
        maps_root / "occupancy/rmul_2027.pgm",
        maps_root / "occupancy/rmul_2027.yaml",
        mode_str="trinary",
    )

    # 2. 定义红蓝通用的地形禁行区（250mm 矮隧道 + 200mm 高地及斜坡口）
    common_terrain_keepouts = [
        # ② 两侧 250mm 净高矮隧道及出入口外扩安全区
        (3.05, 4.00, 6.80, 8.05),
        (8.05, 9.00, -0.05, 1.25),
        # ③ 两侧 200mm 高地台面与斜坡口（全向轮哨兵平地策略严禁上坡防托底卡死）
        (2.35, 4.60, 2.85, 8.00),
        (7.40, 9.65, 0.00, 5.15),
    ]

    # 3. 分别生成红方视角与蓝方视角 Keepout 禁行掩码 (scale 模式: 254=自由0%, 0=绝对禁行100%)
    #    红方出生在左上 (1.25, 6.75)，敌方(蓝方)补给禁区在右下 [9.5, 12.0] x [0.0, 2.0] (外扩 20cm)
    keepout_red = occ_grid.copy()
    keepout_red[keepout_red != 0] = 254
    for box in common_terrain_keepouts:
        fill_world_box(keepout_red, *box, 0)
    fill_world_box(keepout_red, 9.30, 12.05, -0.05, 2.20, 0)  # ① 蓝方补给禁区 (+20cm 安全边)

    write_pgm_and_yaml(
        keepout_red,
        maps_root / "keepout/rmul_2027_keepout_red.pgm",
        maps_root / "keepout/rmul_2027_keepout_red.yaml",
        mode_str="scale",
        occupied_thresh=1.0,
        free_thresh=0.0,
    )

    #    蓝方出生在右下 (10.75, 1.25)，敌方(红方)补给禁区在左上 [0.0, 2.5] x [6.0, 8.0] (外扩 20cm)
    keepout_blue = occ_grid.copy()
    keepout_blue[keepout_blue != 0] = 254
    for box in common_terrain_keepouts:
        fill_world_box(keepout_blue, *box, 0)
    fill_world_box(keepout_blue, -0.05, 2.70, 5.80, 8.05, 0)  # ① 红方补给禁区 (+20cm 安全边)

    write_pgm_and_yaml(
        keepout_blue,
        maps_root / "keepout/rmul_2027_keepout_blue.pgm",
        maps_root / "keepout/rmul_2027_keepout_blue.yaml",
        mode_str="scale",
        occupied_thresh=1.0,
        free_thresh=0.0,
    )

    print(f"[MapEditor] Generated occupancy & keepout maps ({w_px}x{h_px} @ {RES_M}m/px) in {maps_root}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 2027 RMUL 3V3 occupancy and Keepout maps")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Path to robovigor-2027-sentry workspace root",
    )
    args = parser.parse_args()
    build_maps(args.workspace)


if __name__ == "__main__":
    main()
