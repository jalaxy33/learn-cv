import os
import cv2
import numpy as np

os.chdir(os.path.dirname(__file__))


img = cv2.imread("../imgs/Lenna.jpg")


# 按照指定的宽度、高度缩放图片
res = cv2.resize(img, (132, 150))
# 按照比例缩放，如 x,y 轴均放大一倍
res2 = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)

cv2.imshow("shrink", res), cv2.imshow("zoom", res2)
cv2.waitKey(0)
cv2.destroyAllWindows()

# flip
# 参数 2 = 0：垂直翻转(沿 x 轴)，参数 2 > 0: 水平翻转(沿 y 轴)，参数 2 < 0: 水平垂直翻转。
dst = cv2.flip(img, 1)  # 水平翻转

cv2.imshow("flip", dst)
cv2.waitKey(0)
cv2.destroyAllWindows()

# 平移图片
rows, cols = img.shape[:2]

# 定义平移矩阵，需要是 numpy 的 float32 类型
# x 轴平移 100，y 轴平移 50
M = np.float32([[1, 0, 100], [0, 1, 50]])
# 用仿射变换实现平移
dst = cv2.warpAffine(img, M, (cols, rows))

cv2.imshow("shift", dst)
cv2.waitKey(0)
cv2.destroyAllWindows()


# 45°旋转图片并缩小一半
M = cv2.getRotationMatrix2D((cols / 2, rows / 2), 45, 0.5)
dst = cv2.warpAffine(img, M, (cols, rows))

cv2.imshow("rotation", dst)
cv2.waitKey(0)
cv2.destroyAllWindows()
