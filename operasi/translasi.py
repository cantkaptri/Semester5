import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("ok.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
rows, cols = gray.shape

Tx, Ty = 100, 50
M = np.float32([[1,0,Tx],[0,1,Ty]])
trans = cv2.warpAffine(gray, M, (cols, rows))

plt.subplot(1,2,1)
plt.imshow(gray, cmap="gray")
plt.title("Asli")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(trans, cmap="gray")
plt.title(f"Translasi ({Tx},{Ty})")
plt.axis("off")

plt.show()
