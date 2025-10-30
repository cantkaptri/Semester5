import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
import matplotlib.pyplot as plt

gambar = cv2.imread(r'mangga.jpg')
blue = gambar[:, :, 0]  

[M, N] = blue.shape
B_seg = np.zeros((M, N), dtype=np.uint8)

for k in range(M):
    for l in range(N):
        if blue[k, l] > 120:
            B_seg[k, l] = 0
        else:
            B_seg[k, l] = 1

B_seg2 = binary_fill_holes(B_seg).astype(np.uint8)

plt.figure(figsize=(18, 8))

plt.subplot(1, 4, 1)
plt.imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB))
plt.title('Citra asli')
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(blue, cmap='gray')
plt.title('Citra blue')
plt.axis('off')

plt.subplot(1, 4, 3)
plt.hist(blue.ravel(), bins=256, range=(0, 256), color='black')

plt.subplot(1, 4, 4)
plt.imshow(B_seg2, cmap='gray')

plt.show()