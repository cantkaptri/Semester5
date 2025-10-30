import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

img = cv2.imread(r"cabai.png")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

red = np.mean(img[:,:,2]); green = np.mean(img[:,:,1]); blue = np.mean(img[:,:,0])
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h_mean, s_mean, v_mean = np.mean(hsv[:,:,0]), np.mean(hsv[:,:,1]), np.mean(hsv[:,:,2])
lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
l_mean, a_mean, b_mean = np.mean(lab[:,:,0]), np.mean(lab[:,:,1]), np.mean(lab[:,:,2])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); gray_mean = np.mean(gray)
rgb_norm = img.astype(float)/255.0
c, m, y = 1-rgb_norm[:,:,2], 1-rgb_norm[:,:,1], 1-rgb_norm[:,:,0]
c_mean, m_mean, y_mean = np.mean(c), np.mean(m), np.mean(y)

data = {
    "Red": [red], "Green": [green], "Blue": [blue],
    "Hue": [h_mean], "Saturation": [s_mean], "Value": [v_mean],
    "Gray": [gray_mean],
    "L": [l_mean], "A": [a_mean], "B*": [b_mean],
    "Cyan": [c_mean], "Magenta": [m_mean], "Yellow": [y_mean]
}
df = pd.DataFrame(data)

df.to_excel("fitur_warna.xlsx", index=False)

print("=== Fitur Warna ===")
print(df)

plt.figure(figsize=(14,6))

plt.subplot(1,3,1)
plt.imshow(img_rgb)
plt.title("Gambar Asli")
plt.axis("off")

plt.subplot(1,3,2)
for i, col in enumerate(['r','g','b']):
    hist = cv2.calcHist([img_rgb],[i],None,[256],[0,256])
    plt.plot(hist, color=col)
plt.title("Histogram RGB")
plt.xlabel("Intensitas"); plt.ylabel("Jumlah Pixel")

plt.subplot(1,3,3)
labels = list(data.keys())
values = [v[0] for v in data.values()]
plt.bar(labels, values, color="skyblue")
plt.title("Rata-rata Fitur Warna")
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()