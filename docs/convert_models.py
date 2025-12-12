from ultralytics import YOLO
from sys import argv
import cv2 

model = YOLO("yolov8m")
model.export(format="onnx")

# cap = cv2.VideoCapture(argv[1])

# # count = 0
# while True:
#     ret, frame = cap.read()
#     if ret:
#         res = model.track(frame, classes=[0, 1, 2, 3, 5, 8], conf=0.25, verbose=False)[0]
#         disp = res.plot()
    
#         cv2.imshow("obj", disp)
#         cv2.waitKey(10)
#     else: break
#     # count += 1
#     # if count > 1: break

# cap.release()