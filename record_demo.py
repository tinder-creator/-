import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2, numpy as np, math, time
from robomini_interfaces.msg import VisionToGimbal, GimbalToVision

class RecordDemo(Node):
    def __init__(self):
        super().__init__('record_demo')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
        self.create_subscription(Image, '/camera/image_raw', self.img_cb, 10)
        self.create_subscription(GimbalToVision, '/gimbal_to_vision', self.gim_cb, 10)

        self.gy = self.gp = 0.0
        self.cmd_yaw = 0.0
        self.cmd_pitch = 0.20      # 强制抬头看风车
        self.t0 = time.time()
        self.n = 0
        self.get_logger().info("Demo started: look up at rune")

    def gim_cb(self, m):
        self.gy, self.gp = float(m.yaw), float(m.pitch)

    def img_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # 只认亮蓝/青十字，且只保留上半屏（y<0.52h），彻底屏蔽地面蓝线
        mask_cyan = cv2.inRange(hsv, np.array([85, 120, 170]), np.array([100, 255, 255]))
        mask_blue = cv2.inRange(hsv, np.array([100, 150, 170]), np.array([130, 255, 255]))
        mask = cv2.bitwise_or(mask_cyan, mask_blue)
        mask[int(h*0.52):, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13,13), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 60 < area < 3000:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if y < h * 0.52 and bw > 12 and bh > 12:
                    if best is None or area > best[0]:
                        best = (area, x, y, bw, bh)

        cmd = VisionToGimbal()
        cmd.yaw_vel = cmd.yaw_acc = cmd.pitch_vel = cmd.pitch_acc = 0.0
        cmd.mode = 1

        if best:
            area, x, y, bw, bh = best
            cx, cy = x + bw/2, y + bh/2
            cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0,255,0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0,0,255), -1)
            cv2.putText(frame, f"BLUE TARGET area={int(area)}", (x, max(20, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            ey = math.atan2(cx - w/2, 1100.0) * (-1.0)
            ep = math.atan2(h/2 - cy, 1100.0)
            tgt_yaw = max(-0.7, min(0.7, self.gy + ey * 0.6))
            tgt_pitch = max(-0.1, min(0.5, self.gp + ep * 0.6))
            self.cmd_yaw += max(-0.05, min(0.05, tgt_yaw - self.cmd_yaw))
            self.cmd_pitch += max(-0.05, min(0.05, tgt_pitch - self.cmd_pitch))
            state = "TARGET LOCKED"
        else:
            # 没看到时固定抬头 + 轻微左右找
            t = time.time() - self.t0
            tgt_yaw = 0.35 * math.sin(t * 1.0)
            tgt_pitch = 0.22
            self.cmd_yaw += max(-0.04, min(0.04, tgt_yaw - self.cmd_yaw))
            self.cmd_pitch += max(-0.04, min(0.04, tgt_pitch - self.cmd_pitch))
            state = "SEARCHING RUNE"

        cmd.yaw, cmd.pitch = float(self.cmd_yaw), float(self.cmd_pitch)
        self.pub.publish(cmd)

        cv2.putText(frame, "Task2: Camera Live Display", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
        cv2.putText(frame, f"Task1 State: {state}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.putText(frame, f"Task3/4 Yaw:{cmd.yaw:.2f} Pitch:{cmd.pitch:.2f}", (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)

        self.n += 1
        if self.n % 10 == 0:
            print(f"frame={self.n} {state} yaw={cmd.yaw:.2f} pitch={cmd.pitch:.2f}", flush=True)

        cv2.imshow("Task2_Camera_View", frame)
        cv2.waitKey(1)

def main():
    rclpy.init()
    node = RecordDemo()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__': main()
