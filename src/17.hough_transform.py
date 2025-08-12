import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(__file__))


# 霍夫变换常用来在图像中提取直线和圆等几何形状

## 霍夫直线变换 ##

# 1.加载图片，转为二值图
img = cv2.imread("../imgs/opencv-logo.png")
# drawing = np.zeros(img.shape[:], dtype=np.uint8)
drawing = img.copy()
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)

# 2.霍夫直线变换
lines = cv2.HoughLines(edges, 0.8, np.pi / 180, 90)

# 3.将检测的线画出来（注意是极坐标噢）
for line in lines:
    rho, theta = line[0]
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * (a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * (a))

    cv2.line(drawing, (x1, y1), (x2, y2), (0, 0, 255))

cv2.imshow("Hough Lines", drawing)
cv2.waitKey(0)
cv2.destroyAllWindows()


## 统计概率霍夫直线变换 ##

# drawing = np.zeros(img.shape[:], dtype=np.uint8)
drawing = img.copy()
# 3.统计概率霍夫线变换
lines = cv2.HoughLinesP(edges, 0.8, np.pi / 180, 90, minLineLength=50, maxLineGap=10)

# 3.将检测的线画出来
for line in lines:
    x1, y1, x2, y2 = line[0]
    cv2.line(drawing, (x1, y1), (x2, y2), (255, 0, 255), 1, lineType=cv2.LINE_AA)

cv2.imshow("Hough Lines Probabilistic", drawing)
cv2.waitKey(0)
cv2.destroyAllWindows()


## 霍夫圆变换 ##

# drawing = np.zeros(img.shape[:], dtype=np.uint8)
drawing = img.copy()
# 2.霍夫圆变换
circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, 1, 150, param2=40)
circles = np.int32(np.around(circles))

# 将检测的圆画出来
for i in circles[0, :]:
    cv2.circle(drawing, (i[0], i[1]), i[2], (0, 255, 0), 2)  # 画出外圆
    cv2.circle(drawing, (i[0], i[1]), 2, (0, 0, 255), 3)  # 画出圆心


cv2.imshow("Hough Circles", drawing)
cv2.waitKey(0)
cv2.destroyAllWindows()
