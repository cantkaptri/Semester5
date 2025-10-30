import cv2
import matplotlib.pyplot as plt

gambar = cv2.imread("sidikjari.jpg")   
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

gambar_gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

gambar_eq = cv2.equalizeHist(gambar_gray)

plt.figure(figsize=(12,8))

plt.subplot(2,2,1)
plt.imshow(gambar_rgb)
plt.title("Citra Asli")
plt.axis("off")

plt.subplot(2,2,2)
plt.hist(gambar_rgb.ravel(), 256, [0,256], color='black')
plt.title("Histogram Citra Asli")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.subplot(2,2,3)
plt.imshow(gambar_eq, cmap="gray")
plt.title("Citra Setelah Equalization")
plt.axis("off")

plt.subplot(2,2,4)
plt.hist(gambar_eq.ravel(), 256, [0,256], color='red')
plt.title("Histogram Setelah Equalization")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.tight_layout()
plt.show()
