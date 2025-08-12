import os
import cv2

os.chdir(os.path.dirname(__file__))


img = cv2.imread("../imgs/Lenna.jpg")

## Convert to Grayscale ##

img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

cv2.imshow("img", img)
cv2.imshow("gray", img_gray)
cv2.waitKey(0)
cv2.destroyAllWindows()


## All color flags ##

flags = [i for i in dir(cv2) if i.startswith("COLOR_")]
print(flags)


## Convert to hsv ##

img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

cv2.imshow("img_hsv", img_hsv)
cv2.waitKey(0)
cv2.destroyAllWindows()
