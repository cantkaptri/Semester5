import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

mask = np.zeros_like(gray)
step = 40
for y in range(0, mask.shape[0], step*2):
    mask[y:y+step, :] = 255

C = np.bitwise_xor(gray, mask)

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
plt.title("XOR")
plt.axis("off")

plt.show()
