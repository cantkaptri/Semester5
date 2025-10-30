import cv2
import matplotlib.pyplot as plt

gambar = cv2.imread("shape.jpg")
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

negasi_gray = 255 - gray

plt.figure(figsize=(12,6))

plt.subplot(2,2,1)
plt.imshow(gambar_rgb)
plt.title("Citra Asli")
plt.axis("off")

plt.subplot(2,2,2)
plt.hist(gambar_rgb.ravel(), 256, [0,256], color="green")
plt.title("Histogram Citra Asli")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.subplot(2,2,3)
plt.imshow(negasi_gray, cmap="gray")
plt.title("Citra Negasi Grayscale")
plt.axis("off")

plt.subplot(2,2,4)
plt.hist(negasi_gray.ravel(), 256, [0,256], color="red")
plt.title("Histogram Negasi Grayscale")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.tight_layout()
plt.show()
