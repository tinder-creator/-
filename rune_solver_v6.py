import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import math
from robomini_interfaces.msg import VisionToGimbal
from PIL import Image as PILImage, ImageDraw, ImageFont

class UnifiedRuneSolver(Node):
    def __init__(self):
        super().__init__('unified_rune_solver_v6')
        
        self.sub_img = self.create_subscription(Image, '/camera/image_raw', self.image_callback, 10)
        self.sub_info = self.create_subscription(CameraInfo, '/camera/camera_info', self.info_callback, 10)
        self.pub_cmd = self.create_publisher(VisionToGimbal, '/vision_to_gimbal', 10)
        
        self.bridge = CvBridge()
        self.font = self._load_chinese_font()
        
        self.camera_matrix = np.array([[1100.0, 0, 640.0], [0, 1100.0, 360.0], [0, 0, 1]], dtype=np.float32)
        self.dist_coeffs = np.zeros(5, dtype=np.float32)
        
        self.last_yaw = None
        self.last_pitch = None
        self.last_area = 0
        
        self.target_real_width = 0.12 
        self.g = 9.81 
        self.bullet_speed = 15.0 
        self.yaw_direction = 1.0 
        self.pitch_direction = 1.0 

        self.get_logger().info("视觉 V6 节点已启动！")

    def _load_chinese_font(self, size=24):
        for path in ["/usr/share/fonts/truetype/wqy/wqy-microhei.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
            try: return ImageFont.truetype(path, size)
            except IOError: continue
        return ImageFont.load_default()

    def draw_chinese_text(self, cv_img, text, pos, color=(0, 255, 0), font_size=24):
        pil_img = PILImage.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        if getattr(self.font, 'size', None) != font_size:
            self.font = self._load_chinese_font(font_size)
        pil_color = (color[2], color[1], color[0])
        bbox = draw.textbbox(pos, text, font=self.font)
        draw.rectangle([bbox[0]-4, bbox[1]-4, bbox[2]+4, bbox[3]+4], fill=(0, 0, 0))
        draw.text(pos, text, font=self.font, fill=pil_color)
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def info_callback(self, msg):
        self.camera_matrix = np.array(msg.k).reshape((3, 3))
        self.dist_coeffs = np.array(msg.d)

    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask_white = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 60, 255]))
        mask_cyan = cv2.inRange(hsv, np.array([80, 80, 180]), np.array([100, 255, 255]))
        mask_blue = cv2.inRange(hsv, np.array([100, 120, 180]), np.array([140, 255, 255]))
        mask = cv2.bitwise_or(mask_white, cv2.bitwise_or(mask_cyan, mask_blue))
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        roi_mask = np.zeros_like(mask)
        roi_mask[int(h*0.05):int(h*0.85), int(w*0.05):int(w*0.95)] = 255
        mask = cv2.bitwise_and(mask, roi_mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        valid_targets = []
        active_light_area = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 100 or area > 8000: continue
                
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), angle = rect
            aspect_ratio = max(rw, rh) / min(rw, rh) if min(rw, rh) > 0 else 0
            
            if 1.2 < aspect_ratio < 5.0 and max(rw, rh) > 30:
                valid_targets.append({'rect': rect, 'cx': cx, 'cy': cy, 'w': rw, 'h': rh, 'area': area})
                active_light_area += area

        state_text = "未识别"
        draw_color = (128, 128, 128)

        if valid_targets:
            valid_targets.sort(key=lambda x: x['area'], reverse=True)
            main_target = valid_targets[0]
            cx, cy, rw, rh = main_target['cx'], main_target['cy'], main_target['w'], main_target['h']

            if active_light_area > 1000:
                state_text, draw_color = "已激活", (0, 0, 255)
            else:
                state_text, draw_color = "待激活", (0, 255, 255)

            box = cv2.boxPoints(main_target['rect'])
            image_points = np.array(box, dtype=np.float32)
            
            half_w = self.target_real_width / 2.0
            obj_points = np.array([
                [-half_w, -half_w, 0], [ half_w, -half_w, 0],
                [ half_w,  half_w, 0], [-half_w,  half_w, 0]
            ], dtype=np.float32)

            success, rvec, tvec = cv2.solvePnP(obj_points, image_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_IPPE)
            
            if success:
                z_dist = tvec[2][0]
                x_offset = tvec[0][0]
                y_offset = tvec[1][0]

                raw_yaw = math.atan2(x_offset, z_dist) * self.yaw_direction
                raw_pitch = math.atan2(y_offset, z_dist) * self.pitch_direction

                flight_time = z_dist / self.bullet_speed
                drop_compensation = math.atan2(0.5 * self.g * (flight_time ** 2), z_dist)
                predicted_pitch = raw_pitch + drop_compensation * self.pitch_direction

                predicted_yaw = raw_yaw 
                if active_light_area > 1000: 
                    predicted_yaw = raw_yaw + (1.91 * flight_time) * self.yaw_direction

                if self.last_yaw is None:
                    self.last_yaw, self.last_pitch = predicted_yaw, predicted_pitch
                else:
                    self.last_yaw = self.last_yaw * 0.5 + predicted_yaw * 0.5
                    self.last_pitch = self.last_pitch * 0.5 + predicted_pitch * 0.5

                cmd = VisionToGimbal()
                cmd.mode = 2 
                cmd.yaw = float(self.last_yaw)
                cmd.pitch = float(self.last_pitch)
                self.pub_cmd.publish(cmd)
                    
                self.get_logger().info(f"[{state_text}] 距离:{z_dist:.2f}m | yaw:{cmd.yaw:.3f}, pitch:{cmd.pitch:.3f}")

                box_draw = np.array(box, dtype=np.int32)
                cv2.drawContours(frame, [box_draw], 0, (0, 255, 0), 2)
                cv2.circle(frame, (int(cx), int(cy)), int(max(rw, rh)/2), (0, 255, 0), 2)
                cv2.line(frame, (int(cx)-10, int(cy)), (int(cx)+10, int(cy)), (0, 0, 255), 2)
                cv2.line(frame, (int(cx), int(cy)-10), (int(cx), int(cy)+10), (0, 0, 255), 2)

        frame = self.draw_chinese_text(frame, f"状态: {state_text}", (20, 20), color=draw_color, font_size=28)
        frame = self.draw_chinese_text(frame, f"目标数: {len(valid_targets)}", (20, 55), color=(255, 255, 255), font_size=20)

        try:
            cv2.imshow("Real-time Detection", frame)
            cv2.waitKey(1)
        except KeyboardInterrupt:
            cv2.destroyAllWindows()
            rclpy.shutdown()
            exit()

def main(args=None):
    rclpy.init(args=args)
    node = UnifiedRuneSolver()
    rclpy.spin(node)
    node.destroy_node()
    cv2.destroyAllWindows()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
