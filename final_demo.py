import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2, numpy as np, math, time
from robomini_interfaces.msg import VisionToGimbal

HOLD_YAW = 0.0
HOLD_PITCH = 0.22
FIRE_INTERVAL = 0.35   # 约2.8发/s，低于仿真3发/s上限

class FinalDemo(Node):
    def __init__(self):
        super().__init__('final_demo')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
        self.create_subscription(Image, '/camera/image_raw', self.img_cb, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_cb, 10)

        self.fx, self.fy, self.cx0, self.cy0 = 1100.0, 1100.0, 640.0, 360.0
        self.cmd_yaw = HOLD_YAW
        self.cmd_pitch = HOLD_PITCH
        self.target = None
        self.target_t = 0.0
        self.last_fire = 0.0
        self.fire_show_t = 0.0
        self.n = 0

        self.create_timer(0.04, self.ctrl_cb)
        self.get_logger().info("Final Demo: aim + single-shot fire")

    def info_cb(self, m):
        try:
            k = list(m.k)
            self.fx, self.cx0, self.fy, self.cy0 = k[0], k[2], k[4], k[5]
        except Exception:
            pass

    def img_cb(self, msg):
        self.n += 1
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask_cyan = cv2.inRange(hsv, np.array([85, 110, 160]), np.array([100, 255, 255]))
        mask_blue = cv2.inRange(hsv, np.array([100, 130, 160]), np.array([135, 255, 255]))
        mask = cv2.bitwise_or(mask_cyan, mask_blue)

        roi = np.zeros_like(mask)
        roi[int(h * 0.02):int(h * 0.62), int(w * 0.25):int(w * 0.99)] = 255
        mask = cv2.bitwise_and(mask, roi)

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 60 < area < 3000:
                rect = cv2.minAreaRect(cnt)
                (cx, cy), (rw, rh), _ = rect
                mx, mn = max(rw, rh), max(1e-3, min(rw, rh))
                aspect = mx / mn
                if mx > 10 and 0.4 < aspect < 2.8:
                    if best is None or area > best[0]:
                        best = (area, cx, cy, rect)

        now = time.time()
        if best:
            area, cx, cy, rect = best
            self.target = (cx, cy, area)
            self.target_t = now

            yaw = math.atan2(cx - self.cx0, self.fx) * (-1.0)
            pitch = math.atan2(self.cy0 - cy, self.fy) * (1.0)
            dist_est = 85.0 / math.sqrt(area)

            label = "ACTIVE" if area > 450 else "PENDING"
            color = (0, 0, 255) if area > 450 else (0, 255, 255)

            box = np.intp(cv2.boxPoints(rect))
            cv2.drawContours(frame, [box], 0, color, 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 255, 0), -1)
            cv2.putText(frame, f"{label} area={int(area)}", (int(cx)-40, max(25, int(cy)-12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.putText(frame, f"Yaw:{yaw:.2f} Pitch:{pitch:.2f} D:{dist_est:.2f}m",
                        (int(cx)-50, min(h-10, int(cy)+25)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
        else:
            label = "SEARCH"

        firing = (now - self.fire_show_t) < 0.18
        fire_txt = "FIRING!" if firing else "AIM"
        fire_color = (0, 0, 255) if firing else (0, 255, 0)

        cv2.putText(frame, "Task2: Camera Live Display", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f"Task1: State={label}  Target={1 if best else 0}", (15, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Task3/4: {fire_txt}  Yaw={self.cmd_yaw:.2f} Pitch={self.cmd_pitch:.2f}",
                    (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.65, fire_color, 2)

        cv2.imshow("Final_Algorithm_Demo", frame)
        cv2.waitKey(1)

    def ctrl_cb(self):
        now = time.time()
        cmd = VisionToGimbal()
        cmd.yaw_vel = cmd.yaw_acc = cmd.pitch_vel = cmd.pitch_acc = 0.0

        if self.target is not None and (now - self.target_t) < 0.45:
            cx, cy, _ = self.target
            err_yaw = math.atan2(cx - self.cx0, self.fx) * (-1.0)
            err_pitch = math.atan2(self.cy0 - cy, self.fy) * (1.0)

            # 极小幅平滑跟踪，防止甩飞
            self.cmd_yaw += max(-0.015, min(0.015, err_yaw * 0.3))
            self.cmd_pitch += max(-0.012, min(0.012, err_pitch * 0.3))
        else:
            # 丢目标保持抬头视角，不低头
            self.cmd_yaw += (HOLD_YAW - self.cmd_yaw) * 0.05
            self.cmd_pitch += (HOLD_PITCH - self.cmd_pitch) * 0.05

        self.cmd_yaw = max(-0.45, min(0.45, self.cmd_yaw))
        self.cmd_pitch = max(0.05, min(0.40, self.cmd_pitch))

        cmd.yaw = float(self.cmd_yaw)
        cmd.pitch = float(self.cmd_pitch)

        # 有目标时每0.35s单发点射一次
        if self.target is not None and (now - self.target_t) < 0.45 and (now - self.last_fire) >= FIRE_INTERVAL:
            cmd.mode = 2
            self.last_fire = now
            self.fire_show_t = now
            print(f"FIRE! yaw={cmd.yaw:.2f} pitch={cmd.pitch:.2f}", flush=True)
        else:
            cmd.mode = 1

        self.pub.publish(cmd)

def main():
    rclpy.init()
    node = FinalDemo()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
