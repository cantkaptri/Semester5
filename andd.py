import cv2 
import matplotlib.pyplot as plt
import numpy as np

# Baca citra grayscale
citra1 = cv2.imread("persegi.jpg", 0) 
citra2 = cv2.imread("lingkaran.jpg", 0)

# Samakan ukuran citra
citra2 = cv2.resize(citra2, (citra1.shape[1], citra1.shape[0]))

# Threshold jadi biner (0 atau 255)
_, thresh1 = cv2.threshold(citra1, 127, 255, cv2.THRESH_BINARY)
_, thresh2 = cv2.threshold(citra2, 127, 255, cv2.THRESH_BINARY)

citra_and = np.zeros_like(thresh1)  # matriks kosong
for i in range(thresh1.shape[0]):       # baris
    for j in range(thresh1.shape[1]):   # kolom
        if thresh1[i, j] == 255 and thresh2[i, j] == 255:
            citra_and[i, j] = 255
        else:
            citra_and[i, j] = 0

# Tampilkan hasil
plt.figure(figsize=(10,5))

plt.subplot(1,3,1)
plt.title("Citra 1 (Persegi)")
plt.imshow(thresh1, cmap='gray')
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Citra 2 (Lingkaran)")
plt.imshow(thresh2, cmap='gray')
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Citra AND (Manual)")
plt.imshow(citra_and, cmap='gray')
plt.axis("off")

plt.show()
