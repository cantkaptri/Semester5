import cv2
gambar = cv2.imread("kabut.jpg")

cv2.imshow(gambar, "tampilan gambar")
cv2.waitKey(0)
cv2.destroyAllWindows()