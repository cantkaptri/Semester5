import cv2
import matplotlib.pyplot as plt

citra1 = cv2.imread("persegi.jpg", 0) 
citra2 = cv2.imread("lingkaran.jpg", 0)

citra2 = cv2.resize(citra2, (citra1.shape[1], citra1.shape[0]))

_, thresh1 = cv2.threshold(citra1, 127, 255, cv2.THRESH_BINARY)
_, thresh2 = cv2.threshold(citra2, 127, 255, cv2.THRESH_BINARY)

citra_and = cv2.bitwise_and(thresh1, thresh2)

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
plt.title("Citra AND")
plt.imshow(citra_and, cmap='gray')
plt.axis("off")

plt.show()
