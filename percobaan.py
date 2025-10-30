import cv2
import numpy as np
import matplotlib.pyplot as plt

gambar = cv2.imread("kabut.jpg")
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)
gambar_gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

def contrast_stretching(img):
    img_float = img.astype(np.float32)
    min_val = np.min(img_float)
    max_val = np.max(img_float)
    stretched = (img_float - min_val) / (max_val - min_val) * 255
    return stretched.astype(np.uint8)

gambar_rgb_stretch = contrast_stretching(gambar_rgb)

plt.figure(figsize=(14,8))

plt.subplot(3,2,1)
plt.imshow(gambar_rgb)
plt.title("1) Citra Asli")
plt.axis("off")

plt.subplot(3,2,2)
plt.hist(gambar_rgb.ravel(), 256, [0,256], color='green')
plt.title("2) Histogram Citra Asli")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.subplot(3,2,3)
plt.imshow(gambar_gray, cmap="gray")
plt.title("3) Citra Grayscale")
plt.axis("off")

plt.subplot(3,2,4)
plt.hist(gambar_gray.ravel(), 256, [0,256], color='blue')
plt.title("4) Histogram Grayscale")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.subplot(3,2,5)
plt.imshow(gambar_rgb_stretch)
plt.title("5) Citra Hasil RGB Stretching")
plt.axis("off")

plt.subplot(3,2,6)
plt.hist(gambar_rgb_stretch.ravel(), 256, [0,256], color='red')
plt.title("6) Histogram RGB Stretching")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.tight_layout()
plt.show()
