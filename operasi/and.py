import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

mask = np.zeros_like(gray)
cv2.circle(mask, (gray.shape[1]//2, gray.shape[0]//2), 100, 255, -1)

C = np.bitwise_and(gray, mask)

plt.subplot(1,3,1)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(mask, cmap="gray")
plt.title("Mask")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(C, cmap="gray")
plt.title("AND")
plt.axis("off")

plt.show()
