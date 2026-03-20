import cv2
from ultralytics import YOLO
import numpy as np

class TrafficDetector:
    def __init__(self, video_source, model_path='yolov8s.pt'):
        self.model = YOLO(model_path)
        self.cap = cv2.VideoCapture(video_source)
        
        # --- UNIVERSAL WIDE GATES ---
        # These coordinates are designed to cover the FULL left and right halves 
        # of the road, stretching from the horizon to the bottom.
        self.lane1_poly = np.array([
            [50, 400], [480, 400], [450, 800], [0, 800]
        ], np.int32)
        
        self.lane2_poly = np.array([
            [520, 400], [980, 400], [1020, 800], [550, 800]
        ], np.int32)

    def process_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None

        # Standardize frame size to ensure polygons fit every video
        frame = cv2.resize(frame, (1020, 800))

        # Run YOLO Tracking with a persistent state
        results = self.model.track(frame, classes=[2, 3, 5, 7], persist=True, verbose=False)
        
        counts = {"Lane 1": 0, "Lane 2": 0}

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            for box in boxes:
                x1, y1, x2, y2 = map(int, box)
                
                # DETECTION FIX: Use the center-point of the car.
                # If ANY part of the car is in the gate, it will be detected.
                center_point = (int((x1 + x2) / 2), int((y1 + y2) / 2))

                # Check if vehicle is in the Left Half (Lane 1)
                if cv2.pointPolygonTest(self.lane1_poly, center_point, False) >= 0:
                    counts["Lane 1"] += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                
                # Check if vehicle is in the Right Half (Lane 2)
                elif cv2.pointPolygonTest(self.lane2_poly, center_point, False) >= 0:
                    counts["Lane 2"] += 1
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw transparent full-width overlays
        overlay = frame.copy()
        cv2.fillPoly(overlay, [self.lane1_poly], (255, 0, 0))
        cv2.fillPoly(overlay, [self.lane2_poly], (0, 255, 0))
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
        
        cv2.polylines(frame, [self.lane1_poly], True, (255, 0, 0), 2)
        cv2.polylines(frame, [self.lane2_poly], True, (0, 255, 0), 2)
        
        return frame, counts

    def release(self):
        self.cap.release()