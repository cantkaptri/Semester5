import cv2
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize, thin
from skimage.filters import threshold_otsu

img = cv2.imread("tulang.png", cv2.IMREAD_GRAYSCALE)

thresh = threshold_otsu(img)
binary = img > thresh   

thinning = thin(binary)

skeleton = skeletonize(binary)

plt.figure(figsize=(14,4))

plt.subplot(1,4,1)
plt.imshow(img, cmap='gray')
plt.title("Grayscale")
plt.axis('off')

plt.subplot(1,4,2)
plt.imshow(binary, cmap='gray')
plt.title("Segmentasi (Biner)")
plt.axis('off')

plt.subplot(1,4,3)
plt.imshow(thinning, cmap='gray')
plt.title("Thinning")
plt.axis('off')

plt.subplot(1,4,4)
plt.imshow(skeleton, cmap='gray')
plt.title("Skeletonization")
plt.axis('off')

plt.tight_layout()
plt.show()
