import cv2
import matplotlib.pyplot as plt

gambar = cv2.imread("fotografer.jpg")

fotografer = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

median_filtered = cv2.medianBlur(fotografer, 3)

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(fotografer, cmap='gray')
plt.title("Gambar Asli (Grayscale)")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.hist(fotografer.ravel(), 256, [0,256], color='black')
plt.title("Histogram Gambar Asli")

plt.subplot(2, 2, 3)
plt.imshow(median_filtered, cmap='gray')
plt.title("Setelah Median Filter")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.hist(median_filtered.ravel(), 256, [0,256], color='blue')
plt.title("Histogram Setelah Median Filter")

plt.tight_layout()
plt.show()
