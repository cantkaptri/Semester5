import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import opening, closing, disk
from skimage import img_as_ubyte, data

image = data.coins()
gray = img_as_ubyte(image)  

thresh = 100
binary = (gray < thresh).astype(np.uint8)

selem = disk(5)

opened = opening(binary, selem)
closed = closing(binary, selem)

plt.figure(figsize=(12, 6))

plt.subplot(1, 4, 1)
plt.imshow(gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis('off')

plt.subplot(1, 4, 2)
plt.imshow(binary, cmap='gray')
plt.title("Binary Image")
plt.axis('off')

plt.subplot(1, 4, 3)
plt.imshow(opened, cmap='gray')
plt.title("Opening Result")
plt.axis('off')

plt.subplot(1, 4, 4)
plt.imshow(closed, cmap='gray')
plt.title("Closing Result")
plt.axis('off')

plt.tight_layout()
plt.show()
