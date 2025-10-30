import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

mask = np.zeros_like(gray)
pts = np.array([[50,50],[200,100],[100,300]], np.int32)
cv2.fillPoly(mask, [pts], 255)

C = np.bitwise_or(gray, mask)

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
plt.title("OR")
plt.axis("off")

plt.show()
