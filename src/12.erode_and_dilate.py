import os
import cv2
import numpy as np

os.chdir(os.path.dirname(__file__))

img = cv2.imread("../imgs/handwritten-i.png", 0)


kernel_shape = (20, 20)

kernel = np.ones(kernel_shape, np.uint8)
# kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_shape)  # 矩形结构
# kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_shape)  # 椭圆结构
# kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, kernel_shape)  # 十字形结构


erosion = cv2.erode(img, kernel)  # 腐蚀
dilation = cv2.dilate(img, kernel)  # 膨胀

cv2.imshow("Morph", np.hstack((img, erosion, dilation)))
cv2.waitKey(0)
cv2.destroyAllWindows()


## 开/闭运算 ##
# 先腐蚀后膨胀叫开运算（因为先腐蚀会分开物体，这样容易记住），其作用是：分离物体，消除小区域。
# 闭运算则相反：先膨胀后腐蚀（先膨胀会使白色的部分扩张，以至于消除/"闭合"物体里面的小黑洞，所以叫闭运算）

opening = cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel)  # 开运算
closing = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)  # 闭运算

cv2.imshow("Morph", np.hstack((img, opening, closing)))
cv2.waitKey(0)
cv2.destroyAllWindows()


## 其他形态学操作 ## 

# 形态学梯度：膨胀图减去腐蚀图，dilation - erosion
gradient = cv2.morphologyEx(img, cv2.MORPH_GRADIENT, kernel)

# 顶帽：原图减去开运算后的图：src - opening
tophat = cv2.morphologyEx(img, cv2.MORPH_TOPHAT, kernel)

# 黑帽：闭运算后的图减去原图：closing - src
blackhat = cv2.morphologyEx(img, cv2.MORPH_BLACKHAT, kernel)

cv2.imshow("Morph", np.hstack((img, gradient, tophat, blackhat)))
cv2.waitKey(0)
cv2.destroyAllWindows()
