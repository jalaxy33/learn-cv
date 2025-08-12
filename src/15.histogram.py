import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(__file__))

img = cv2.imread("../imgs/Lenna.jpg", 0)

## draw histogram ##

hist1 = cv2.calcHist([img], [0], None, [256], [0, 256]) # 性能：0.025288 s
hist2, bins = np.histogram(img.ravel(), 256, [0, 256])  # 性能：0.020628 s
hist3 = np.bincount(img.ravel(), minlength=256)  # 性能：0.003163 s

plt.hist(img.ravel(), 256, [0, 256])
# plt.plot(hist1)
# plt.plot(hist2)
# plt.plot(hist3)
plt.show()


## Equalize histogram ##

equ = cv2.equalizeHist(img)
cv2.imshow("equalization", np.hstack((img, equ)))  # 并排显示
cv2.waitKey(0)
cv2.destroyAllWindows()

# 自适应均衡化，参数可选
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
cl1 = clahe.apply(img)
cv2.imshow("CLAHE", np.hstack((img, equ, cl1)))  # 并排显示
cv2.waitKey(0)
cv2.destroyAllWindows()
