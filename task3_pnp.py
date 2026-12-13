import cv2
import numpy as np
import math

# ====== 任务3：位姿解算与角度计算 ======
# 打开工业相机
cap = cv2.VideoCapture(2) # 如果你的相机是3，这里改3
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# 目标物体的物理尺寸（假设为100mm x 100mm的方块）
obj_points = np.array([[-50, -50, 0], [50, -50, 0], [50, 50, 0], [-50, 50, 0]], dtype=np.float64)
# 相机内参（近似值）
camera_matrix = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]], dtype=np.float64)
dist_coeffs = np.zeros((5, 1))

while True:
    ret, frame = cap.read()
    if not ret: break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000: 
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
            
            if len(approx) == 4:
                # 核心：解算位姿
                img_points = approx.astype(np.float64).reshape(4, 2)
                success, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs)
                
                if success:
                    cv2.drawContours(frame, [approx], -1, (0, 255, 0), 2)
                    
                    # 提取平移向量计算角度
                    z_dist = tvec[2][0] / 1000.0
                    x_dist = tvec[0][0] / 1000.0
                    y_dist = tvec[1][0] / 1000.0
                    yaw = math.atan2(x_dist, z_dist) * (180.0 / math.pi)
                    pitch = math.atan2(y_dist, z_dist) * (180.0 / math.pi)
                    
                    # 在画面上显示角度
                    info = f"Yaw: {yaw:.1f} Pitch: {pitch:.1f} Z: {z_dist:.2f}m"
                    cv2.putText(frame, info, (int(img_points[0][0]), int(img_points[0][1])-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # 终端打印
                    print(f"解算成功 -> Yaw: {yaw:6.2f}度, Pitch: {pitch:6.2f}度, 距离: {z_dist:.2f}米")

    cv2.imshow("Task 3 - PnP Solver", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
