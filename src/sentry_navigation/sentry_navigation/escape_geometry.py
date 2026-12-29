"""全向脱困的几何与进度判断。只使用标准库，便于离线测试。"""
from dataclasses import dataclass
import math
from ctypes import c_float
from typing import Sequence


# CostmapMetaData.resolution 的线上类型为 float32。
MIN_RESOLUTION = c_float(0.005).value
MAX_RESOLUTION = c_float(0.1).value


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
                and MIN_RESOLUTION <= self.resolution <= MAX_RESOLUTION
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

    def scan(self, x, y, yaw, distance, radius, margin, directions, weights=None):
        """返回实际检查过的方向和评分，供控制与 RViz 共用。"""
        if not 4 <= directions <= 144:
            raise ValueError('directions outside 4..144')
        angles = [yaw + math.pi + math.tau * i / directions for i in range(directions)]
        scores = [self.score(x, y, a, distance, radius, margin) for a in angles]
        samples = math.ceil((distance + margin) / (0.5 * self.resolution)) + 1
        return angles, scores, rank(scores, samples, weights)

    def choose(self, x, y, yaw, distance, radius, margin, directions):
        angles, _, chosen = self.scan(x, y, yaw, distance, radius, margin, directions)
        return None if chosen is None else angles[chosen]


@dataclass(frozen=True)
class Weights:
    mean: float = 0.30
    prefix: float = 0.20
    width: float = 0.30
    center: float = 0.20

    def __post_init__(self):
        values = (self.mean, self.prefix, self.width, self.center)
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values) or not any(values):
            raise ValueError('weights must be in [0,1] and not all zero')


def sectors(scores):
    """从任一阻挡方向切开圆环，最后一次迭代回到切点，保证末段也被输出。"""
    if not scores:
        return
    if None not in scores:
        yield list(range(len(scores)))
        return
    cut = scores.index(None)
    group = []
    for offset in range(1, len(scores) + 1):
        i = (cut + offset) % len(scores)
        if scores[i] is not None:
            group.append(i)
        elif group:
            yield group
            group = []


def rank(scores, samples, weights=None):
    """硬障碍从不参与排名。只选择已检查的射线，不插值出未验证的角度。"""
    w = weights or Weights()
    best = None
    for group in sectors(scores):
        count = len(group)
        # 达到 120° 后不再奖励更宽的出口。全圆可行时没有边界，也没有中心。
        narrow = max(0., 1. - 3. * count / len(scores))
        for pos, i in enumerate(group):
            prefix, mean = scores[i]
            edge = 0. if count == len(scores) else abs(2*pos + 1 - count) / count
            cost = (w.mean * mean / 252. + w.prefix * prefix / samples
                    + w.width * narrow + w.center * edge)
            # 同分选更宽的出口，再优先靠近车后方。
            key = (cost, -count, min(i, len(scores)-i), i)
            if best is None or key < best:
                best = key
    return None if best is None else best[-1]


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
