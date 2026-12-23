"""Directional stopping envelope for the standalone Gazebo demo only."""
import math


def speed_limit(points, vx, vy, radius, delay, brake):
    """Return maximum translational speed along (vx, vy), in m/s."""
    speed = math.hypot(vx, vy)
    if speed < 1e-6:
        return math.inf
    ux, uy = vx / speed, vy / speed
    gap = math.inf
    for x, y in points:
        along = x * ux + y * uy
        side = abs(y * ux - x * uy)
        if along > 0 and side < radius:
            gap = min(gap, along - math.sqrt(radius**2 - side**2))
    loss = brake * delay
    return math.sqrt(loss**2 + 2 * brake * max(0., gap)) - loss


def motion_limit(points, vx, vy, ax, ay, radius, delay, brake, maximum):
    """Return translation scale and a diagnostic without overriding Nav2's direction."""
    if not all(map(math.isfinite, (vx, vy, ax, ay))):
        return 0., 'invalid_velocity'
    if math.hypot(ax, ay) > speed_limit(points, ax, ay, radius, delay, brake) + .02:
        return 0., 'braking'
    speed = math.hypot(vx, vy)
    if speed < 1e-9:
        return 1., 'no_translation'
    cap = min(maximum, speed_limit(points, vx, vy, radius, delay, brake))
    scale = min(1., cap / speed)
    return scale, ('blocked' if scale == 0 else 'limited' if scale < 1 else 'clear')


def corner_step(points, pose, path, grid, radius, delay, brake, maximum, *, release=False):
    """Find a short, non-approaching step along the DWB path in standalone world."""
    x, y, yaw = pose
    if not path or not all(map(math.isfinite, pose)):
        return None
    # DWB path is ordered. Avoid shortcutting through an inside corner.
    closest = .60
    start = None
    for i, ((ax, ay), (bx, by)) in enumerate(zip(path, path[1:])):
        dx, dy = bx-ax, by-ay
        u = max(0., min(1., ((x-ax)*dx+(y-ay)*dy)/max(dx*dx+dy*dy, 1e-12)))
        cx, cy = ax+u*dx, ay+u*dy
        distance = math.hypot(cx-x, cy-y)
        if distance < closest:
            closest, start, px, py = distance, i, cx, cy
    if start is None:
        return None
    remaining = .42
    for tx, ty in path[start+1:]:
        segment = math.hypot(tx-px, ty-py)
        if segment >= remaining:
            px += (tx-px)*remaining/segment
            py += (ty-py)*remaining/segment
            break
        remaining -= segment
        px, py = tx, ty
    if not .25 <= math.hypot(px-x, py-y) <= .85:
        return None
    ox, oy, res, width, height, data = grid
    if res <= 0 or len(data) != width * height:
        return None
    heading = math.atan2(py-y, px-x)
    nearby = [(a,b) for a,b in points if math.hypot(a,b) <= radius + .35]
    if not nearby:
        return None
    best = None
    nearest = min(math.hypot(a,b) for a,b in nearby)
    if release and nearest >= radius:
        return None
    offsets = range(-180, 180, 10) if release else range(-85, 90, 5)
    for offset in offsets:
        theta = heading + math.radians(offset)
        ux, uy = math.cos(theta-yaw), math.sin(theta-yaw)
        # Reject any motion toward a return already within the guard.
        if any(a*ux+b*uy >= -1e-5 for a,b in nearby if math.hypot(a,b) <= radius+.01):
            continue
        speed = min(.10 if release else .16, maximum)
        if speed_limit(nearby, ux, uy, radius, delay, brake) < speed:
            continue
        # Check 20 cm of swept centre on the inflated map and against raw hits.
        for a,b in nearby:
            d = min(.20, max(0., a*ux+b*uy))
            clearance = math.hypot(a-d*ux,b-d*uy)
            if d > 0 and clearance < radius:
                break
        else:
            peak = 0
            for j in range(1, 11):
                col = math.floor((x+.02*j*math.cos(theta)-ox)/res)
                row = math.floor((y+.02*j*math.sin(theta)-oy)/res)
                if not (0 <= col < width and 0 <= row < height):
                    break
                cost = data[row*width+col]
                if cost < 0 or cost >= 99:
                    break
                peak = max(peak, cost)
            else:
                progress = math.hypot(px-x,py-y)-math.hypot(px-x-.2*math.cos(theta),py-y-.2*math.sin(theta))
                exit_gap = min(math.hypot(a-.2*ux,b-.2*uy) for a,b in nearby)
                if release:
                    # Only step away if the full segment opens meaningful space.
                    if exit_gap < max(radius+.02, nearest+.08):
                        continue
                    score = exit_gap + .3*progress - .0004*peak
                else:
                    if progress <= .005:
                        continue
                    score = progress + .6*min(.60, exit_gap) - .0004*peak
                if best is None or score > best[0]:
                    best = (score, speed*ux, speed*uy)
    return best[1:] if best else None



def spin_command(w, speed, nearest, scale, enabled, rate):
    # Preserve sharp turns, docking, and obstacle manoeuvres.
    if not enabled or scale < 1. or abs(w) > 0.5:
        return w
    blend = min(1., max(0., (speed - .25) / .25),
                max(0., (nearest - 1.) / .5))
    return w + blend * (rate - w)


def main(args=None):
    import signal

    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from sensor_msgs.msg import LaserScan
    from nav_msgs.msg import Odometry, OccupancyGrid, Path

    class Guard(Node):
        def __init__(self):
            super().__init__('sim_guard')
            for key, default in dict(radius=0.45, delay=0.30, brake=1.5,
                                     timeout=0.30, max_speed=1.2).items():
                value = self.declare_parameter(key, default).value
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(key)
                setattr(self, key, value)
            self.declare_parameter('travel_spin', False)
            self.declare_parameter('spin_rate', 0.35)
            self.times = [-math.inf] * 3
            self.points = []
            self.next_report = 0.0
            self.last_mode = None
            self.pub = self.create_publisher(Twist, '/sentry_sim/cmd_vel', 1)
            self.create_subscription(Twist, '/sim_nav/request', self.command, 1)
            self.create_subscription(LaserScan, '/scan_obstacles', self.scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
            self.grid_time = self.plan_time = -math.inf
            self.pose = self.grid = self.since = None
            self.path = []
            self.release_origin = None
            self.release_until = -math.inf
            self.detail = 'idle'
            self.create_subscription(Path, '/transformed_global_plan', self.plan_cb, 1)
            self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self.grid_cb, 1)
            self.create_timer(0.025, self.tick)

        def follow_corner(self, now, v, actual, scale, reason):
            self.detail = 'waiting'
            if self.pose is not None and self.release_origin is not None:
                moved = math.dist(self.pose[:2], self.release_origin)
                if moved > .50:
                    self.release_origin = None
            active = self.since is not None and .25 <= now-self.since <= 3.
            request = math.hypot(v.x, v.y)
            if (reason not in ('blocked', 'limited') or self.nearest > (.65 if active else .56)
                    or request < .10 or scale*request > (.50 if active else .18)):
                self.since = None
                self.release_until = -math.inf
                return None
            if self.since is None or now < self.since:
                self.since = now
            elapsed = now - self.since
            if elapsed < .25 or math.hypot(actual.x, actual.y) > .20:
                return None
            if elapsed > 3.:
                self.detail = 'window_elapsed'
                return None
            if not (0 <= now-self.plan_time < .30 and 0 <= now-self.grid_time < .50):
                self.detail = 'stale_plan_or_grid'
                return None
            if self.pose is None or self.grid is None or len(self.path) < 2:
                self.detail = 'missing_pose_grid_or_path'
                return None
            args = (self.points, self.pose, self.path, self.grid, self.radius,
                    self.delay, self.brake, min(self.max_speed, request))
            step = corner_step(*args)
            if step is not None:
                self.detail = 'corner_slide'
                return step
            self.detail = 'no_safe_step'
            if elapsed < .55 or reason != 'blocked':
                return None
            if self.release_origin is not None and (
                    now >= self.release_until or math.dist(self.pose[:2], self.release_origin) >= .12):
                self.detail = 'release_limit'
                return None
            step = corner_step(*args, release=True)
            if step is not None:
                if self.release_origin is None:
                    self.release_origin = self.pose[:2]
                    self.release_until = now + 1.2
                self.detail = 'corner_release'
            return step

        def plan_cb(self, msg):
            self.plan_time = self.now_sec()
            self.path = [(p.pose.position.x, p.pose.position.y) for p in msg.poses
                         if msg.header.frame_id == 'world']

        def grid_cb(self, msg):
            info = msg.info
            self.grid = None
            if msg.header.frame_id != 'world' or abs(info.origin.orientation.w) < .9999:
                return
            self.grid_time = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            self.grid = (info.origin.position.x, info.origin.position.y, info.resolution,
                         info.width, info.height, msg.data)


        def now_sec(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def command(self, msg):
            self.cmd = msg
            self.times[0] = self.now_sec()

        def odom(self, msg):
            # Standalone spawn publishes identity world -> odom.
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            self.pose = (p.x, p.y, yaw) if msg.header.frame_id == 'odom' else None
            self.vel = msg.twist.twist.linear
            t = msg.header.stamp
            self.times[1] = t.sec + t.nanosec * 1e-9

        def scan(self, msg):
            self.times[2] = -math.inf
            if msg.header.frame_id != 'base_footprint':
                return
            pts = []
            for i, r in enumerate(msg.ranges):
                if math.isfinite(r) and msg.range_min <= r <= msg.range_max:
                    a = msg.angle_min + i * msg.angle_increment
                    pts.append((r * math.cos(a), r * math.sin(a)))
            if pts:
                self.nearest = min(math.hypot(*p) for p in pts)
                self.points = pts
                t = msg.header.stamp
                self.times[2] = t.sec + t.nanosec * 1e-9

        def tick(self):
            out = Twist()
            now = self.now_sec()
            stale = [key for key, t in zip(('request', 'odom', 'scan'), self.times)
                     if not 0 <= now - t <= self.timeout]
            reason = 'stale_or_missing=' + ','.join(stale)
            if stale:
                self.since = None
            if not stale:
                v, w, actual = self.cmd.linear, self.cmd.angular.z, self.vel
                scale, reason = motion_limit(
                    self.points, v.x, v.y, actual.x, actual.y,
                    self.radius, self.delay, self.brake, self.max_speed)
                if not math.isfinite(w):
                    scale, reason = 0., 'invalid_velocity'
                step = self.follow_corner(now, v, actual, scale, reason)
                if step is not None:
                    out.linear.x, out.linear.y = step
                    reason = self.detail
                elif scale > 0:
                    out.linear.x, out.linear.y = v.x * scale, v.y * scale
                    rate = self.get_parameter('spin_rate').value
                    out.angular.z = spin_command(
                        w, math.hypot(v.x, v.y), self.nearest, scale,
                        self.get_parameter('travel_spin').value and
                        math.isfinite(rate) and 0 < abs(rate) <= 0.5, rate)
                if reason == 'blocked':
                    reason += (f' detail={self.detail} path={len(self.path)} age={now-self.plan_time:.2f}'
                               f' grid_age={now-self.grid_time:.2f}')
                reason += (f' output=({out.linear.x:.2f},{out.linear.y:.2f})'
                           f' nearest={self.nearest:.3f}m'
                           f' request=({v.x:.2f},{v.y:.2f})'
                           f' odom=({actual.x:.2f},{actual.y:.2f}) request_scale={scale:.2f}')
            mode = reason.split()[0]
            entering = mode in ('corner_slide', 'corner_release') and mode != self.last_mode
            self.last_mode = mode
            if entering or now >= self.next_report or self.next_report - now > 2.:
                self.next_report = now + 1.
                if stale != ['request'] or hasattr(self, 'cmd') and now - self.times[0] < 10.:
                    self.get_logger().info(reason)
            self.pub.publish(out)

    # Keep the ROS context alive until the final stop command is published.
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = Guard()
    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        while not stopping and rclpy.ok():
            # Wall-time bound also lets us exit when Gazebo is paused.
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        try:
            if node.context.ok():
                node.pub.publish(Twist())
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
            node.destroy_node()
            rclpy.try_shutdown()
