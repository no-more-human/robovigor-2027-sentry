"""全向脱困的几何与进度判断。只使用标准库，便于离线测试。"""
from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class Grid:
    width: int
    height: int
    resolution: float
    ox: float
    oy: float
    data: Sequence[int]

    def __post_init__(self):
        if not (self.width > 0 and self.height > 0
                and len(self.data) == self.width * self.height
                and 0.005 <= self.resolution <= 0.1
                and math.isfinite(self.ox) and math.isfinite(self.oy)):
            raise ValueError('invalid local costmap')

    def score(self, x, y, angle, distance, radius, margin):
        """先检查整段圆形车体扫过的区域，再比较高代价前缀和平均代价。"""
        if not (0 <= distance <= 0.30 and 0.35 <= radius <= 1
                and 0.05 <= margin <= 0.5 and math.isfinite(angle)):
            return None
        x, y = x - self.ox, y - self.oy
        length = distance + margin
        c, s = math.cos(angle), math.sin(angle)
        end_x, end_y = x + length * c, y + length * s
        r = self.resolution
        if not (min(x, end_x) > radius and min(y, end_y) > radius
                and max(x, end_x) + radius < self.width * r
                and max(y, end_y) + radius < self.height * r):
            return None

        # 将每个硬障碍栅格用外接圆包住，保守地检查它到运动线段的最短距离。
        # 253 已考虑车体内切半径，只检查中心线，避免对它再膨胀一次。
        limit2 = (radius + r / math.sqrt(2)) ** 2
        left = math.floor((min(x, end_x) - radius) / r)
        right = math.floor((max(x, end_x) + radius) / r)
        bottom = math.floor((min(y, end_y) - radius) / r)
        top = math.floor((max(y, end_y) + radius) / r)
        for j in range(bottom, top + 1):
            dy = (j + 0.5) * r - y
            for i in range(left, right + 1):
                if self.data[j * self.width + i] < 254:
                    continue
                dx = (i + 0.5) * r - x
                along = min(length, max(0., dx * c + dy * s))
                if (dx - along * c)**2 + (dy - along * s)**2 <= limit2:
                    return None

        steps = math.ceil(length / (0.5 * r))
        prefix = total = 0
        for k in range(steps + 1):
            offset = k * length / steps
            i = math.floor((x + offset * c) / r)
            j = math.floor((y + offset * s) / r)
            cost = self.data[j * self.width + i]
            if cost >= 253:
                return None
            if prefix == k and cost >= 150:
                prefix += 1
            total += cost
        return prefix, total / (steps + 1)

    def choose(self, x, y, yaw, distance, radius, margin, directions):
        if not 4 <= directions <= 144:
            raise ValueError('directions outside 4..144')
        best = angle = None
        for i in range(directions):
            # 同分时保留首选的车后方。返回的方向固定在 odom 中。
            candidate = yaw + math.pi + math.tau * i / directions
            score = self.score(x, y, candidate, distance, radius, margin)
            if score is not None and (best is None or score < best):
                best, angle = score, candidate
        return angle


def body_velocity(angle, yaw, speed):
    return speed * math.cos(angle - yaw), speed * math.sin(angle - yaw)


def valid_goal(distance, speed, seconds):
    # BackUp.speed 为 float32，允许 0.15 的序列化舍入误差。
    return (0.05 <= distance <= 0.30 and 0.05 <= speed <= 0.15000001
            and distance / speed < seconds <= 10.0)


@dataclass
class Motion:
    x0: float
    y0: float
    angle: float
    target: float
    speed: float
    last_time: float = 0.0
    last_distance: float = 0.0

    def progress(self, x, y, elapsed):
        """沿期望方向的投影才算进展，防止侧滑或定位跳变被算成完成。"""
        dx, dy = x - self.x0, y - self.y0
        c, s = math.cos(self.angle), math.sin(self.angle)
        forward, lateral = dx*c + dy*s, dy*c - dx*s
        if not (abs(lateral) <= 0.05 and -0.03 <= forward <= self.target + 0.04
                and forward <= self.speed * elapsed + 0.05):
            raise ValueError('unexpected displacement')
        if forward >= self.last_distance + 0.01:
            self.last_distance, self.last_time = forward, elapsed
        if elapsed - self.last_time > 1.0 and forward < self.target:
            raise ValueError('no progress')
        return max(0., forward)
