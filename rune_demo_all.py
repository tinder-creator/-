import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from geometry_msgs.msg import Point
from std_msgs.msg import String
import cv2, numpy as np, math, time, json
from robomini_interfaces.msg import VisionToGimbal, GimbalToVision

YAW_SIGN = -1.0
PITCH_SIGN = 1.0
FIRE_TH = 0.09
COOLDOWN = 0.35

class DemoNode(Node):
    def __init__(self):
        super().__init__('rune_demo_all')
        self.bridge = CvBridge()
        self.pub_cmd = self.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
        self.pub_px = self.create_publisher(Point, '/rune_target_pixels', 10)

        self.create_subscription(Image, '/camera/image_raw', self.img_cb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)
        self.create_subscription(GimbalToVision, '/gimbal_to_vision', self.gim_cb, 10)
        self.create_subscription(String, '/rune/blue/lights', self.lights_cb, 10)

        self.fx, self.fy, self.cx0, self.cy0 = 1100.0, 1100.0, 640.0, 360.0
        self.gy = self.gp = 0.0
        self.pending = False
        self.last_target = None
        self.last_fire = 0.0
        self.cmd_yaw = None
        self.cmd_pitch = None
        self.frame_no = 0
        self.get_logger().info("Demo Node Started (Task1 UI + Task4 Control)")

    def info_cb(self, m):
        try:
            k = list(m.k)
            self.fx, self.cx0, self.fy, self.cy0 = k[0], k[2], k[4], k[5]
        except Exception: pass

    def gim_cb(self, m):
        self.gy, self.gp = float(m.yaw), float(m.pitch)
        if self.cmd_yaw is None:
            self.cmd_yaw, self.cmd_pitch = self.gy, self.gp

    def lights_cb(self, msg):
        try:
            d = json.loads(msg.data)
            self.pending = any(t == 'pending' for t in d.get('targets', []))
        except Exception: pass

    def img_cb(self, msg):
        self.frame_no += 1
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 只认高亮蓝/青十字，彻底屏蔽白色台子/地面蓝线
        mask_cyan = cv2.inRange(hsv, np.array([85, 120, 170]), np.array([100, 255, 255]))
        mask_blue = cv2.inRange(hsv, np.array([100, 140, 170]), np.array([135, 255, 255]))
        mask = cv2.bitwise_or(mask_cyan, mask_blue)

        # 屏蔽下半屏地面/台子，只留上半屏风车区域
        mask[int(h * 0.58):, :] = 0
        mask[:, :int(w * 0.03)] = 0
        mask[:, int(w * 0.98):] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100 or area > 6000: continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), _ = rect
            if cy > h * 0.58: continue
            if max(rw, rh) < 15: continue
            cands.append((area, cx, cy, rect))

        state_str = "ACTIVE (已激活)" if self.pending else "PENDING / SEARCH"
        color = (0, 255, 255) if self.pending else (0, 255, 0)

        cmd = VisionToGimbal()
        cmd.yaw_vel = cmd.yaw_acc = cmd.pitch_vel = cmd.pitch_acc = 0.0

        if cands:
            cands.sort(key=lambda c: c[0], reverse=True)
            area, cx, cy, rect = cands[0]
            self.last_target = (cx, cy)

            # 发布像素供数据链展示
            p = Point(); p.x, p.y, p.z = float(cx), float(cy), float(area)
            self.pub_px.publish(p)

            # 计算角度 (任务3/4)
            ey = math.atan2(cx - self.cx0, self.fx) * YAW_SIGN
            ep = math.atan2(self.cy0 - cy, self.fy) * PITCH_SIGN

            desired_yaw = max(-0.8, min(0.8, self.gy + ey))
            desired_pitch = max(-0.45, min(0.45, self.gp + ep + 0.04))

            # 平滑步进
            self.cmd_yaw = self.cmd_yaw + max(-0.12, min(0.12, desired_yaw - self.cmd_yaw))
            self.cmd_pitch = self.cmd_pitch + max(-0.12, min(0.12, desired_pitch - self.cmd_pitch))

            now = time.time()
            aligned = abs(ey) < FIRE_TH and abs(ep) < FIRE_TH
            cmd.mode = 2 if aligned and (now - self.last_fire > COOLDOWN) else 1
            if cmd.mode == 2:
                self.last_fire = now
                state_str = "ACTIVE / FIRING (已激活开火)"
                color = (0, 0, 255)

            cmd.yaw, cmd.pitch = float(self.cmd_yaw), float(self.cmd_pitch)

            box = np.intp(cv2.boxPoints(rect))
            cv2.drawContours(frame, [box], 0, color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"Yaw:{cmd.yaw:.2f} Pitch:{cmd.pitch:.2f} Area:{int(area)}",
                        (int(cx)+10, int(cy)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
        else:
            # 没找到时缓慢回中抬头，保证风车在视野内
            self.cmd_yaw = self.cmd_yaw * 0.92
            self.cmd_pitch = self.cmd_pitch * 0.92 + 0.01
            cmd.mode = 1
            cmd.yaw, cmd.pitch = float(self.cmd_yaw), float(self.cmd_pitch)

        self.pub_cmd.publish(cmd)

        # 任务1 图像标注
        cv2.putText(frame, f"State: {state_str}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.putText(frame, f"Targets: {len(cands)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.imshow("Task1_4_Detection", frame)
        cv2.waitKey(1)

def main():
    rclpy.init()
    node = DemoNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__': main()
