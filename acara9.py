import cv2
import matplotlib.pyplot as plt

# 1. Baca gambar
gambar = cv2.imread("timun.jpg")   # ganti path sesuai file kamu
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

# 2. Konversi ke grayscale
sirih = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

# 3. Tampilkan hasil grayscale
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(sirih, cmap="gray")
plt.title("Citra Grayscale")
plt.axis("off")

# 4. Histogram citra grayscale
plt.subplot(1,2,2)
plt.hist(sirih.ravel(), 256, [0,256], color='green')
plt.title("Histogram Citra")
plt.xlabel("Intensitas Pixel")
plt.ylabel("Jumlah Pixel")

plt.show()
