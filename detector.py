import cv2
from ultralytics import YOLO
import numpy as np

# 1. Load the pre-trained YOLOv8 model (Small version for speed)
model = YOLO('yolov8s.pt') 

# 2. Define Lane Coordinates (Example: adjust these to your video)
# Format: [x1, y1], [x2, y2], ...
lane1_polygon = np.array([[100, 400], [400, 400], [350, 800], [50, 800]], np.int32)
lane2_polygon = np.array([[450, 400], [750, 400], [850, 800], [500, 800]], np.int32)

def is_inside(point, polygon):
    # Standard OpenCV function to check if a point is inside a shape
    return cv2.pointPolygonTest(polygon, point, False) >= 0

video_path = "traffic_video.mp4" # Replace with your file
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    # 3. Run YOLO detection
    results = model(frame, classes=[2, 3, 5, 7]) # Classes for Car, Motorbike, Bus, Truck

    lane1_count = 0
    lane2_count = 0

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        for box in boxes:
            x1, y1, x2, y2 = box
            # Calculate bottom-center point of the vehicle
            center_point = (int((x1 + x2) / 2), int(y2))
            
            # Check which lane the vehicle is in
            if is_inside(center_point, lane1_polygon):
                lane1_count += 1
            elif is_inside(center_point, lane2_polygon):
                lane2_count += 1

            # Draw for visualization
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

    # 4. Display counts on screen
    cv2.putText(frame, f"Lane 1: {lane1_count}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    cv2.putText(frame, f"Lane 2: {lane2_count}", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Traffic Monitor", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()