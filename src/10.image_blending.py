import os
import cv2

os.chdir(os.path.dirname(__file__))

img1 = cv2.imread("../imgs/Lenna.jpg")
img2 = cv2.imread("../imgs/opencv-logo.png")

img1 = cv2.resize(img1, (512, 512))
img2 = cv2.resize(img2, (512, 512))

# 进行图像融合
blended = cv2.addWeighted(img1, 0.7, img2, 0.3, 0)

cv2.imshow("Blended Image", blended)
cv2.waitKey(0)
cv2.destroyAllWindows()


# 把 logo 放在左上角，所以我们只关心这一块区域
rows, cols = img2.shape[:2]
roi = img1[:rows, :cols]

# 创建掩膜
img2gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
ret, mask = cv2.threshold(img2gray, 10, 255, cv2.THRESH_BINARY)
mask_inv = cv2.bitwise_not(mask)

# 保留除 logo 外的背景
img1_bg = cv2.bitwise_and(roi, roi, mask=mask_inv)
dst = cv2.add(img1_bg, img2)  # 进行融合
img1[:rows, :cols] = dst  # 融合后放在原图上

cv2.imshow("Blended Image", img1)
cv2.waitKey(0)
cv2.destroyAllWindows()
