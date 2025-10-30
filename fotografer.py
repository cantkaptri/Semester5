import cv2
import matplotlib.pyplot as plt

gambar = cv2.imread("fotografer.jpg")
fotografer = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

median_filtered = cv2.medianBlur(fotografer, 3)
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(fotografer, cmap='gray')
plt.title("Gambar Asli (Grayscale)")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(median_filtered, cmap='gray')
plt.title("Gambar Setelah Median Filter")
plt.axis("off")

plt.show()