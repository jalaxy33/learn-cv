import os
import cv2

os.chdir(os.path.dirname(__file__))


img = cv2.imread("../imgs/Lenna.jpg")

## pixel value ##

px = img[100, 100]  # BGR format
print(px)  # prints pixel value at (100, 100)

px_blue = img[100, 100, 0]  # blue channel value
print(px_blue)  # prints blue channel value at (100, 100)


img[100, 90] = [255, 255, 255]


## Attributes ##

print(img.shape)  # (316, 316, 3)
# 形状中包括行数、列数和通道数
height, width, channels = img.shape
# img 是灰度图的话：height, width = img.shape

print(img.dtype)  # uint8
print(img.size)  # 316*316*3=301056


## Region of Interest (ROI) ##

face = img[100:200, 115:188]
cv2.imshow("face", face)
cv2.waitKey(0)
cv2.destroyAllWindows()


## Channel Split/Merge ##

b, g, r = cv2.split(img)
img = cv2.merge((b, g, r))

b = img[:, :, 0]
cv2.imshow("blue", b)
cv2.waitKey(0)
cv2.destroyAllWindows()
