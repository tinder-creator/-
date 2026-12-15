import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
from geometry_msgs.msg import Point

class RuneDetectorPub(Node):
    def __init__(self):
        super().__init__('rune_detector_pub')
        self.sub = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.pub = self.create_publisher(Point, '/rune_target_pixels', 10)
        self.bridge = CvBridge()
        self.n = 0
        self.get_logger().info("Detector stable: blue cross cluster, keep lower area")

    def image_callback(self, msg):
        self.n += 1
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask_cyan = cv2.inRange(hsv, np.array([85, 110, 150]), np.array([100, 255, 255]))
        mask_blue = cv2.inRange(hsv, np.array([100, 120, 150]), np.array([140, 255, 255]))
        mask = cv2.bitwise_or(mask_cyan, mask_blue)

        # 只裁最底下地面，保留 88% 高度，避免抬头后目标被切掉
        mask[int(h * 0.88):, :] = 0
        mask[:, :int(w * 0.02)] = 0
        mask[:, int(w * 0.98):] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 20 or area > 2000:
                continue
            M = cv2.moments(cnt)
            if M["m00"] <= 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            cnt_mask = np.zeros_like(mask)
            cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)
            mean_v = cv2.mean(hsv[:, :, 2], mask=cnt_mask)[0]
            if mean_v < 140:
                continue
            bars.append((cx, cy, area))

        used = [False] * len(bars)
        clusters = []
        for i in range(len(bars)):
            if used[i]:
                continue
            group = []
            stack = [i]
            used[i] = True
            while stack:
                k = stack.pop()
                group.append(bars[k])
                x1, y1, _ = bars[k]
                for j in range(len(bars)):
                    if not used[j]:
                        x2, y2, _ = bars[j]
                        if math.hypot(x1 - x2, y1 - y2) < 120:
                            used[j] = True
                            stack.append(j)

            tot_area = sum(g[2] for g in group)
            sx = sum(g[0] * g[2] for g in group) / tot_area
            sy = sum(g[1] * g[2] for g in group) / tot_area
            xs = [g[0] for g in group]
            ys = [g[1] for g in group]
            bw = max(xs) - min(xs)
            bh = max(ys) - min(ys)

            if tot_area < 120 or tot_area > 2500:
                continue
            if bw > 220 or bh > 220:
                continue
            if sy < h * 0.88:
                clusters.append((tot_area, sx, sy, bw, bh, len(group)))

        if clusters:
            # 优先选最亮的/最大的十字
            clusters.sort(key=lambda c: c[0], reverse=True)
            tot_area, cx, cy, bw, bh, cntn = clusters[0]

            p = Point()
            p.x, p.y, p.z = float(cx), float(cy), float(tot_area)
            self.pub.publish(p)

            if self.n % 5 == 0:
                print(f"px=({cx:.0f},{cy:.0f}) area={tot_area:.0f} n={cntn}", flush=True)

            x0 = int(cx - bw / 2 - 8)
            y0 = int(cy - bh / 2 - 8)
            x1 = int(cx + bw / 2 + 8)
            y1 = int(cy + bh / 2 + 8)
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)

        cv2.imshow("Rune_Detection", frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = RuneDetectorPub()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
