# train.py - Sugarcane Node Detection Training with YOLOv8s

from ultralytics import YOLO
import os, shutil

# Path to dataset config
data_path = os.path.join("dataset", "data.yaml")

print("🔍 Using dataset config:", data_path)

# Load YOLOv8s (better accuracy than yolov8n)
model = YOLO("yolov8s.pt")

# Train
results = model.train(
    data=data_path,
    epochs=100,        # increase epochs for better accuracy
    imgsz=640,
    batch=16,
    name="sugarcane-model"
)

# Save best model at root
best_model = "runs/detect/sugarcane-model/weights/best.pt"
if os.path.exists(best_model):
    shutil.copy(best_model, "best.pt")
    print("✅ Training complete. Model saved as best.pt")
