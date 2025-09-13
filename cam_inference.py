# cam_inference.py

import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Apply Gaussian blur (kernel size 5x5, sigma = 0 for auto)
    frame = cv2.GaussianBlur(frame, (5, 5), 0)

    # Run YOLO inference
    results = model(frame, stream=True, conf=0.5, verbose=False)

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            # Direct label from model
            label_name = model.names[cls]
            label = f"{label_name} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.imshow("YOLO Cam Inference (Gaussian Filtered)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
