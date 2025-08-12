import os
import cv2

os.chdir(os.path.dirname(__file__))


# load image （0 for grayscale, 1 for color, -1 for unchanged）
img = cv2.imread("../imgs/Lenna.jpg", 0)

# display image
cv2.imshow("lena", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


# 先定义窗口，后显示图片
cv2.namedWindow("lena2", cv2.WINDOW_NORMAL)  # default = cv2.WINDOW_AUTOSIZE
cv2.imshow("lena2", img)
cv2.waitKey(0)
cv2.destroyAllWindows()


# save image
cv2.imwrite("../imgs/Lenna_gray.jpg", img)
