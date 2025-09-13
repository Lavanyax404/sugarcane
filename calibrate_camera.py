import cv2
import numpy as np
import glob

# Set chessboard size (number of inner corners per a row and column)
chessboard_size = (7, 6)
objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
obj_points, img_points = [], []

images = glob.glob('./calibration_images/*.jpg')

for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
    if ret:
        obj_points.append(objp)
        img_points.append(corners)
        cv2.drawChessboardCorners(img, chessboard_size, corners, ret)
        cv2.imshow('img', img)
        cv2.waitKey(100)

cv2.destroyAllWindows()

# Camera calibration
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, gray.shape[::-1], None, None)
np.savez("calibration_data.npz", mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)
print("Calibration complete and saved.")

# Measure pixel-per-inch at cane's height (manually)
# Place a 1-inch marker, capture, then click endpoints
img = cv2.imread('./calibration_images/sample_with_ruler.jpg')
cv2.imshow("Measurement", img)
coords = []

def click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        coords.append((x, y))
        print(f"Clicked: {x}, {y}")

cv2.setMouseCallback("Measurement", click)
cv2.waitKey(0)
cv2.destroyAllWindows()
if len(coords) == 2:
    inch_dist = np.linalg.norm(np.array(coords[0]) - np.array(coords[1]))
    print(f"Pixels per inch: {inch_dist}")
    with open("pixels_per_inch.txt", "w") as f:
        f.write(str(inch_dist))
