import os
import cv2
import numpy as np

os.chdir(os.path.dirname(__file__))

img = cv2.imread("../imgs/Lenna.jpg", 0)

# 先阈值分割
_, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# 再进行 Canny 边缘检测
edges = cv2.Canny(thresh, 30, 70)

cv2.imshow("canny", np.hstack((img, edges)))
cv2.waitKey(0)
