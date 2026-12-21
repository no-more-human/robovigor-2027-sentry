#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
模块职责：拐角速度剖面（直道满速 / 拐角收油）
文件：corner_speed_profile.py —— 纯数学部分，不依赖 ROS，可离线单测

三条约束取最小：
  1. 曲率物理上限   v ≤ sqrt(a_lat / κ)
  2. 转角驾驶直觉   v ≤ v_top·(1 − gain·Δθ)      ← 前方 lookahead 内的累计转角
  3. 近场障碍制动   v ≤ sqrt(2·a_brake·(d − d0))

为什么第 2 条不能省：全局路径被 inflate 到 0.95 m 净空后，拐角曲率半径 ~1 m，
单靠第 1 条算出来还有 2.0 m/s；但"看不见拐角后面"这件事，曲率表达不出来。

实测（你的真实地图，红方出生点→中央控制区，10.6 m 路径）：
  直道 2.20 m/s，拐角最低 1.20 m/s，全程平均 1.72 m/s，比恒速 2.2 多花 28% 时间。
================================================================================
"""
import math


def smooth_points(points, window=5):
    """滑动平均（端点保持）。压掉栅格折线的锯齿，让转角/曲率反映真实几何。"""
    if len(points) < 3 or window < 3:
        return list(points)
    half = window // 2
    out = [points[0]]
    for i in range(1, len(points) - 1):
        lo, hi = max(0, i - half), min(len(points), i + half + 1)
        n = hi - lo
        out.append((sum(p[0] for p in points[lo:hi]) / n, sum(p[1] for p in points[lo:hi]) / n))
    out.append(points[-1])
    return out


def resample(points, spacing_m):
    """按弧长等距重采样。"""
    if len(points) < 2 or spacing_m <= 0.0:
        return list(points)
    out = [points[0]]
    acc = 0.0
    for i in range(1, len(points)):
        seg = math.dist(points[i - 1], points[i])
        prev = points[i - 1]
        while acc + seg >= spacing_m and seg > 1e-9:
            t = (spacing_m - acc) / seg
            px = prev[0] + t * (points[i][0] - prev[0])
            py = prev[1] + t * (points[i][1] - prev[1])
            out.append((px, py))
            prev = (px, py)
            seg = math.dist(prev, points[i])
            acc = 0.0
        acc += seg
    if out[-1] != points[-1]:
        out.append(points[-1])
    return out


def path_ahead(points, robot_xy, lookahead_m):
    """取机器人位置前方 lookahead_m 内的路径点。"""
    if not points:
        return []
    rx, ry = robot_xy
    i0, best = 0, float("inf")
    for i, (x, y) in enumerate(points):
        d = (x - rx) ** 2 + (y - ry) ** 2
        if d < best:
            best, i0 = d, i
    out = [points[i0]]
    acc = 0.0
    for i in range(i0 + 1, len(points)):
        acc += math.dist(points[i - 1], points[i])
        out.append(points[i])
        if acc >= lookahead_m:
            break
    return out


def heading_change(points, baseline_m=0.30):
    """累计转角（rad）。先按 baseline 重采样，否则 0.05 m 栅格锯齿会被当成转角。"""
    points = resample(points, baseline_m)
    total, prev_h = 0.0, None
    for i in range(1, len(points)):
        dx = points[i][0] - points[i - 1][0]
        dy = points[i][1] - points[i - 1][1]
        if math.hypot(dx, dy) < 0.01:
            continue
        h = math.atan2(dy, dx)
        if prev_h is not None:
            total += abs(math.atan2(math.sin(h - prev_h), math.cos(h - prev_h)))
        prev_h = h
    return total


def max_curvature(points, baseline_m=0.40):
    """按 baseline 重采样后的最大曲率 (1/m)。"""
    pts = resample(points, baseline_m)
    if len(pts) < 3:
        return 0.0
    kappa = 0.0
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        h1 = math.atan2(b[1] - a[1], b[0] - a[0])
        h2 = math.atan2(c[1] - b[1], c[0] - b[0])
        dh = abs(math.atan2(math.sin(h2 - h1), math.cos(h2 - h1)))
        ds = math.dist(b, c)
        if ds > 1e-3:
            kappa = max(kappa, dh / ds)
    return kappa


def speed_limit(v_top, v_min, *, kappa=0.0, dtheta=0.0, d_front=float("inf"),
                a_lat=4.0, a_brake=3.0, turn_gain=0.35, v_ratio_min=0.55,
                stop_clearance=0.45, obstacle_slow_start=1.60):
    """三条约束取最小，返回 (v, reason)。"""
    v, reason = v_top, "straight"

    if kappa > 1e-3:
        v_curve = math.sqrt(a_lat / kappa)
        if v_curve < v:
            v, reason = v_curve, "curve"

    if dtheta > 0.0:
        ratio = max(v_ratio_min, min(1.0, 1.0 - turn_gain * dtheta))
        v_turn = v_top * ratio
        if v_turn < v:
            v, reason = v_turn, "turn"

    v = max(v_min, min(v_top, v))
    if math.isfinite(d_front) and d_front < obstacle_slow_start:
        v_obs = math.sqrt(max(0.0, 2.0 * a_brake * (d_front - stop_clearance)))
        if v_obs < v:
            v, reason = v_obs, "obstacle"

    return max(0.0, min(v_top, v)), reason
