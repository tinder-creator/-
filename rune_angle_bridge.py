import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
import math
import time
import json
from robomini_interfaces.msg import VisionToGimbal, GimbalToVision

YAW_SIGN = -1.0
PITCH_SIGN = 1.0
MAX_YAW = 0.90
MAX_PITCH = 0.45

GRAVITY = 9.81
BULLET_SPEED_DEFAULT = 12.0
DROP_SCALE = 0.50          # 下坠补偿保守一点
LEAD_TIME = 0.12           # 提前量
FIRE_TH = 0.055            # 放宽开火阈值，避免永远不开火
FIRE_CONFIRM = 2
FIRE_COOLDOWN = 0.35       # 冷却，限速点射
MAX_SHOTS_PER_PENDING = 3  # 每靶最多3发防超额扣分
NO_TARGET_TIMEOUT = 0.45
MAX_STEP = 0.14

class Bridge(Node):
    def __init__(self):
        super().__init__('rune_angle_bridge')
        self.px = None
        self.area = 0.0
        self.t = 0.0
        self.gy = self.gp = 0.0
        self.bullet_speed = BULLET_SPEED_DEFAULT

        self.cmd_yaw = self.cmd_pitch = None
        self.last_cx = self.last_cy = None
        self.last_px_t = 0.0
        self.vx = self.vy = 0.0

        self.pending_exists = False
        self.last_lights_time = 0.0
        self.targets_key = None
        self.shots_on_pending = 0
        self.last_fire_time = 0.0
        self.aligned_frames = 0
        self.n = 0

        self.fx, self.fy, self.cx0, self.cy0 = 1100.0, 1100.0, 640.0, 360.0

        self.create_subscription(Point, '/rune_target_pixels', self.px_cb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)
        self.create_subscription(GimbalToVision, '/gimbal_to_vision', self.gim_cb, 10)
        self.create_subscription(String, '/rune/blue/lights', self.lights_cb, 10)
        self.pub = self.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
        self.create_timer(0.04, self.timer_cb)
        self.get_logger().info("Bridge stable: look-up search + drop comp + single shot")

    def lights_cb(self, msg):
        try:
            data = json.loads(msg.data)
            targets = data.get("targets", [])
            self.pending_exists = any(t == "pending" for t in targets)
            self.last_lights_time = time.time()

            key = tuple(targets)
            if key != self.targets_key:
                self.targets_key = key
                self.shots_on_pending = 0
                self.aligned_frames = 0
        except Exception:
            pass

    def info_cb(self, m):
        try:
            k = m.k
            self.fx, self.cx0 = k[0], k[2]
            self.fy, self.cy0 = k[4], k[5]
        except Exception:
            pass

    def gim_cb(self, m):
        self.gy, self.gp = float(m.yaw), float(m.pitch)
        if getattr(m, 'bullet_speed', 0) and m.bullet_speed > 1.0:
            self.bullet_speed = float(m.bullet_speed)
        if self.cmd_yaw is None:
            self.cmd_yaw, self.cmd_pitch = self.gy, self.gp

    def px_cb(self, m):
        now = time.time()
        cx, cy = float(m.x), float(m.y)
        self.area = float(m.z)
        if self.last_cx is not None and (now - self.last_px_t) > 0.01:
            dt = now - self.last_px_t
            if math.hypot(cx - self.last_cx, cy - self.last_cy) < 150:
                rvx = max(-1500.0, min(1500.0, (cx - self.last_cx) / dt))
                rvy = max(-1500.0, min(1500.0, (cy - self.last_cy) / dt))
                self.vx = 0.7 * self.vx + 0.3 * rvx
                self.vy = 0.7 * self.vy + 0.3 * rvy
            else:
                self.vx = self.vy = 0.0
        self.last_cx, self.last_cy = cx, cy
        self.last_px_t = now
        self.px = (cx, cy)
        self.t = now

    def step(self, cur, target, max_step):
        d = target - cur
        if d > max_step: d = max_step
        if d < -max_step: d = -max_step
        return cur + d

    def timer_cb(self):
        now = time.time()
        cmd = VisionToGimbal()
        cmd.yaw_vel = cmd.yaw_acc = cmd.pitch_vel = cmd.pitch_acc = 0.0

        if self.cmd_yaw is None:
            self.cmd_yaw, self.cmd_pitch = self.gy, self.gp

        if now - self.last_lights_time > 1.0:
            self.pending_exists = False

        # 没目标：抬头+左右扫视找风车
        if self.px is None or (now - self.t) > NO_TARGET_TIMEOUT:
            scan_yaw = 0.55 * math.sin(now * 1.8)
            scan_pitch = 0.25   # 关键：抬头到 0.25 rad 左右找风车
            self.cmd_yaw = self.step(self.gy, scan_yaw, MAX_STEP * 0.7)
            self.cmd_pitch = self.step(self.gp, scan_pitch, MAX_STEP * 0.7)
            cmd.mode = 1
            cmd.yaw = float(self.cmd_yaw)
            cmd.pitch = float(self.cmd_pitch)
            self.pub.publish(cmd)
            self.aligned_frames = 0
            self.n += 1
            if self.n % 20 == 0:
                print(f"searching up... out=({cmd.yaw:.3f},{cmd.pitch:.3f})", flush=True)
            return

        cx, cy = self.px
        px_pred = cx + self.vx * LEAD_TIME
        py_pred = cy + self.vy * LEAD_TIME

        err_yaw = math.atan2(px_pred - self.cx0, self.fx) * YAW_SIGN
        err_pitch = math.atan2(self.cy0 - py_pred, self.fy) * PITCH_SIGN

        drop_comp = 0.0
        if self.area > 100:
            dist = 85.0 / math.sqrt(self.area)
            dist = max(0.8, min(7.0, dist))
            t_flight = dist / max(5.0, self.bullet_speed)
            drop_comp = math.atan2(0.5 * GRAVITY * t_flight * t_flight, dist) * DROP_SCALE

        total_pitch_err = err_pitch + drop_comp * PITCH_SIGN

        desired_yaw = max(-MAX_YAW, min(MAX_YAW, self.gy + err_yaw))
        desired_pitch = max(-MAX_PITCH, min(MAX_PITCH, self.gp + total_pitch_err))

        self.cmd_yaw = self.step(self.cmd_yaw, desired_yaw, MAX_STEP)
        self.cmd_pitch = self.step(self.cmd_pitch, desired_pitch, MAX_STEP)

        if abs(err_yaw) < FIRE_TH and abs(total_pitch_err) < FIRE_TH:
            self.aligned_frames += 1
        else:
            self.aligned_frames = 0

        in_cd = (now - self.last_fire_time) < FIRE_COOLDOWN
        ammo_ok = self.shots_on_pending < MAX_SHOTS_PER_PENDING

        if self.pending_exists and ammo_ok and (not in_cd) and self.aligned_frames >= FIRE_CONFIRM:
            cmd.mode = 2
            self.last_fire_time = now
            self.shots_on_pending += 1
            self.aligned_frames = 0
            print(f"FIRE #{self.shots_on_pending} err=({err_yaw:.3f},{err_pitch:.3f}) drop={drop_comp:.3f}", flush=True)
        else:
            cmd.mode = 1

        cmd.yaw = float(self.cmd_yaw)
        cmd.pitch = float(self.cmd_pitch)
        self.pub.publish(cmd)

        self.n += 1
        if self.n % 10 == 0:
            print(f"px=({cx:.0f},{cy:.0f}) area={self.area:.0f} err=({err_yaw:.3f},{err_pitch:.3f}) totalP={total_pitch_err:.3f} out=({cmd.yaw:.3f},{cmd.pitch:.3f}) pend={self.pending_exists} mode={cmd.mode}", flush=True)

def main(args=None):
    rclpy.init(args=args)
    node = Bridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
