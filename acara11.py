import cv2
import numpy as np
import matplotlib.pyplot as plt

gambar = cv2.imread("sidikjari.jpg")   
gambar_rgb = cv2.cvtColor(gambar, cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

cerah = cv2.convertScaleAbs(gray, alpha=1, beta=50)   
gelap = cv2.convertScaleAbs(gray, alpha=1, beta=-50)  
min_val = np.min(gray)
max_val = np.max(gray)
contrast = ((gray - min_val) / (max_val - min_val)) * 255
contrast = contrast.astype(np.uint8)

plt.figure(figsize=(12,8))

plt.subplot(2,3,1)
plt.imshow(gambar_rgb)
plt.title("Citra Asli")
plt.axis("off")

plt.subplot(2,3,2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(2,3,3)
plt.imshow(cerah, cmap="gray")
plt.title("Brightness (+50)")
plt.axis("off")

plt.subplot(2,3,4)
plt.imshow(gelap, cmap="gray")
plt.title("Darkness (-50)")
plt.axis("off")

plt.subplot(2,3,5)
plt.imshow(contrast, cmap="gray")
plt.title("Contrast Stretching")
plt.axis("off")

plt.show()

plt.figure(figsize=(15,5))

plt.subplot(1,4,1)
plt.hist(gray.ravel(), 256, [0,256], color='black')
plt.title("Histogram Grayscale")

plt.subplot(1,4,2)
plt.hist(cerah.ravel(), 256, [0,256], color='red')
plt.title("Histogram Brightness")

plt.subplot(1,4,3)
plt.hist(gelap.ravel(), 256, [0,256], color='blue')
plt.title("Histogram Darkness")

plt.subplot(1,4,4)
plt.hist(contrast.ravel(), 256, [0,256], color='green')
plt.title("Histogram Contrast Stretching")

plt.show()
