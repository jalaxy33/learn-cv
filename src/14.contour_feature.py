import os
import cv2
import numpy as np

os.chdir(os.path.dirname(__file__))

img = cv2.imread("../imgs/opencv-logo.png", 0)
_, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, hierarchy = cv2.findContours(thresh, 3, 2)

cnt = contours[3]

img_color1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
img_color2 = np.copy(img_color1)
cv2.drawContours(img_color1, [cnt], 0, (0, 0, 255), 2)


area = cv2.contourArea(cnt)  # 轮廓面积
perimeter = cv2.arcLength(cnt, True)  # 轮廓周长

print("Area:", area)
print("Perimeter:", perimeter)

M = cv2.moments(cnt)  # 图像矩
cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]  # 质心
cv2.circle(img_color1, (int(cx), int(cy)), 5, (255, 0, 0), -1)

x, y, w, h = cv2.boundingRect(cnt)  # 外接矩形
cv2.rectangle(img_color1, (x, y), (x + w, y + h), (0, 255, 0), 2)

rect = cv2.minAreaRect(cnt)  # 最小外接矩形
box = cv2.boxPoints(rect)
box = np.int32(box)
cv2.drawContours(img_color1, [box], 0, (255, 255, 0), 2)


(x, y), radius = cv2.minEnclosingCircle(cnt)  # 最小外接圆
(x, y, radius) = np.int32((x, y, radius))  # 圆心和半径取整
cv2.circle(img_color1, (x, y), radius, (255, 0, 255), 2)


ellipse = cv2.fitEllipse(cnt)  #  拟合椭圆
cv2.ellipse(img_color1, ellipse, (255, 255, 0), 2)


cv2.imshow("Contours", img_color1)
cv2.waitKey(0)
cv2.destroyAllWindows()
