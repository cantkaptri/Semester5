import cv2
import matplotlib.pyplot as plt

# Baca gambar
img = cv2.imread("ok.jpg")  # ganti path
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Tampilkan
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Citra Asli")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(gray, cmap="gray")
plt.title("Citra Grayscale")
plt.axis("off")

plt.show()
