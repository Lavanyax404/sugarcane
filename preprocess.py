import cv2
import os

def apply_gaussian_filter(folder_path):
    for img_name in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue
        filtered = cv2.GaussianBlur(img, (5, 5), 0)
        cv2.imwrite(img_path, filtered)

# Apply to dataset images
for split in ["train/images", "valid/images", "test/images"]:
    folder = os.path.join("dataset", split)
    if os.path.exists(folder):
        apply_gaussian_filter(folder)

print("✅ Gaussian filtering applied to dataset images.")
