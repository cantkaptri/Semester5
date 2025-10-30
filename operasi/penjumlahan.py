import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

k = 50  # konstanta
C = np.clip(gray.astype(int) + k, 0, 255).astype(np.uint8)

plt.subplot(1,2,1)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(C, cmap="gray")
plt.title(f"Penjumlahan +{k}")
plt.axis("off")

plt.show()
