import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize, thin

gambar = cv2.imread(r'huruf.png')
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

thinning = thin(B_seg2, max_num_iter=25)

skeletoning = skeletonize(B_seg2)

plt.figure(figsize=(18, 8))

plt.subplot(1, 5, 1)
plt.imshow(cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB))
plt.title('Citra asli')
plt.axis('off')

plt.subplot(1, 5, 2)
plt.imshow(blue, cmap='gray')
plt.title('Citra blue')
plt.axis('off')

plt.subplot(1, 5, 3)
plt.imshow(thinning, cmap='gray')
plt.title('Citra Thin')
plt.axis('off')

plt.subplot(1, 5, 4)
plt.imshow(skeletoning, cmap='gray')
plt.title('Citra Skel')
plt.axis('off')

plt.subplot(1, 5, 5)
plt.imshow(B_seg2, cmap='gray')
plt.title("Citra inverse")

plt.show()