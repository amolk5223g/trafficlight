import cv2
import os

# 1. Check if file exists
video_path = "videoplayback (1).mp4"
if not os.path.exists(video_path):
    print(f"Error: Could not find {video_path} in the folder!")
    exit()

cap = cv2.VideoCapture(video_path)
ret, frame = cap.read()

if not ret:
    print("Error: Could not read the video frame.")
    cap.release()
    exit()

# Scale down frame if it's too big for your screen
frame = cv2.resize(frame, (1280, 720))

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"[{x}, {y}],") # This prints to your terminal
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Point Selector", frame)

print("INSTRUCTIONS:")
print("1. Click 4 points for Lane 1 (trapezoid shape).")
print("2. Click 4 points for Lane 2.")
print("3. Press any key to close.")

cv2.imshow("Point Selector", frame)
cv2.setMouseCallback("Point Selector", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()
cap.release()