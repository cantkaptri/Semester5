import cv2
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
L = 256

neg = (L-1) - gray

plt.subplot(1,2,1)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(neg, cmap="gray")
plt.title("Negatif")
plt.axis("off")

plt.show()
