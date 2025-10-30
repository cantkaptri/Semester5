import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

flip_h = np.fliplr(gray)
flip_v = np.flipud(gray)

plt.subplot(1,3,1)
plt.imshow(gray, cmap="gray")
plt.title("Asli")
plt.axis("off")

plt.subplot(1,3,2)
plt.imshow(flip_h, cmap="gray")
plt.title("Horizontal")
plt.axis("off")

plt.subplot(1,3,3)
plt.imshow(flip_v, cmap="gray")
plt.title("Vertical")
plt.axis("off")

plt.show()
