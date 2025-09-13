import cv2
from ultralytics import YOLO
import numpy as np
from hardware_control import conveyor_start, conveyor_stop, blade_cut, cleanup
import time

# Load calibration data
data = np.load('calibration_data.npz')
mtx, dist = data['mtx'], data['dist']
with open("pixels_per_inch.txt") as f:
    PIXELS_PER_INCH = float(f.read())

# Load YOLOv8 model
model = YOLO("best.pt")

# Conveyor parameters
CONVEYOR_SPEED_IPS = 2.0  # inches per second, adjust as per your belt
FRAME_INTERVAL = 0.05  # seconds between frames
cut_queue = []

def pixel_to_inches(x_px):
    # If camera is fixed and perpendicular, simple mapping:
    return x_px / PIXELS_PER_INCH

def get_cut_positions(node_x):
    return node_x - PIXELS_PER_INCH, node_x + PIXELS_PER_INCH

# Start conveyor
conveyor_start()
cap = cv2.VideoCapture(0)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Undistort image (optional)
        frame = cv2.undistort(frame, mtx, dist)
        results = model(frame, conf=0.5, verbose=False)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                label = model.names[cls]
                if label == "node":  # or "bud" etc.
                    node_x = (x1 + x2) / 2
                    node_x_in = pixel_to_inches(node_x)
                    cut_left, cut_right = get_cut_positions(node_x)
                    # Save for tracking; real system may use encoder pulses instead
                    cut_queue.append({"left": cut_left, "right": cut_right, "timestamp": time.time()})

        # Check any cuts to fire based on conveyor distance
        for cut in list(cut_queue):
            elapsed = time.time() - cut['timestamp']
            travel_dist = elapsed * CONVEYOR_SPEED_IPS * PIXELS_PER_INCH
            # If travel_dist reaches cut left position, stop and cut
            if travel_dist >= abs(cut['left'] - node_x):
                conveyor_stop()
                blade_cut()
                conveyor_start()
                cut_queue.remove(cut)
        cv2.imshow("YOLO Inference", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        time.sleep(FRAME_INTERVAL)
finally:
    cap.release()
    cv2.destroyAllWindows()
    conveyor_stop()
    cleanup()
