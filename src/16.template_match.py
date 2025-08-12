import os
import cv2

os.chdir(os.path.dirname(__file__))

# 1.读入原图和模板
img_rgb = cv2.imread("../imgs/lenna.jpg")
img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
template = cv2.imread("../imgs/face.png", 0)
h, w = template.shape[:2]

# 2.标准相关模板匹配
res = cv2.matchTemplate(img_gray, template, cv2.TM_CCOEFF)
min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)

left_top = max_loc  # 左上角
right_bottom = (left_top[0] + w, left_top[1] + h)  # 右下角
cv2.rectangle(img_rgb, left_top, right_bottom, 255, 2)  # 画出矩形位置

# 4.显示结果
cv2.imshow("Detected", img_rgb)
cv2.waitKey(0)
cv2.destroyAllWindows()
