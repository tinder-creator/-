import cv2
import numpy as np
import math
import os
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class SimVisionNode(Node):
    def __init__(self):
        super().__init__('sim_vision_node')
        self.bridge = CvBridge()
        
        # 订阅仿真环境的图像话题
        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        
        # PnP 物理参数
        self.obj_points = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], dtype=np.float64)
        self.camera_matrix = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]], dtype=np.float64)
        self.dist_coeffs = np.zeros((5, 1))
        
        self.get_logger().info("✅ 仿真视觉节点已启动，等待仿真图像...")

    def image_callback(self, msg):
        try:
            # 把 ROS 图像转成 OpenCV 图像
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"图像转换失败: {e}")
            return

        # --- 核心识别逻辑（找黑色方块）---
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        target_found = False
        yaw, pitch = 0.0, 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 1000: # 仿真里目标可能比较小，把面积阈值调低一点
                peri = cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
                
                if len(approx) == 4:
                    img_points = approx.astype(np.float64).reshape(4, 2)
                    success, rvec, tvec = cv2.solvePnP(self.obj_points, img_points, self.camera_matrix, self.dist_coeffs)
                    
                    if success:
                        target_found = True
                        cv2.drawContours(frame, [approx], -1, (0, 255, 0), 2)
                        z_dist = tvec[2][0] / 1000.0
                        x_dist = tvec[0][0] / 1000.0
                        y_dist = tvec[1][0] / 1000.0
                        yaw = math.atan2(x_dist, z_dist) * (180.0 / math.pi)
                        pitch = math.atan2(y_dist, z_dist) * (180.0 / math.pi)
                        
                        cv2.putText(frame, f"Yaw:{yaw:.1f} Pitch:{pitch:.1f}", (int(img_points[0][0]), int(img_points[0][1])-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    break

        # --- 发送控制指令 ---
        if target_found:
            self.get_logger().info(f"🎯 追踪目标！发送 Yaw: {yaw:.2f}, Pitch: {pitch:.2f}")
            # 直接用系统命令发送，完美绕过 import 报错！
            cmd = f'ros2 topic pub --once /vision_to_gimbal robomini_interfaces/msg/VisionToGimbal "{{mode: 2, yaw: {yaw}, pitch: {pitch}, yaw_vel: 0.0, yaw_acc: 0.0, pitch_vel: 0.0, pitch_acc: 0.0}}" > /dev/null 2>&1'
            os.system(cmd)

        # 显示画面（用于录屏）
        cv2.imshow("Sim Vision", frame)
        cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = SimVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        cv2.destroyAllWindows()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
