import cv2
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("bola.png")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

hist = cv2.calcHist([gray], [0], None, [256], [0,256])

gray_blur = cv2.medianBlur(gray, 5)
edges = cv2.Canny(gray, 100, 200)

binary_mask = np.zeros_like(gray)

circles = cv2.HoughCircles(
    edges,
    cv2.HOUGH_GRADIENT,  
    dp=1.2,              
    minDist=300,         
    param1=20,           
    param2=60,           
    minRadius=20,        
    maxRadius=100        
)

output_mask = binary_mask.copy()
img_hough = img_rgb.copy()
bola_crop = None

if circles is not None:
    circles = np.uint16(np.around(circles))
    for (x, y, r) in circles[0, :1]:   
        cv2.circle(img_hough, (x, y), r, (0, 255, 0), 2)
        cv2.circle(img_hough, (x, y), 2, (255, 0, 0), 3)

        cv2.circle(output_mask, (x, y), r, 255, 2)

        x1, y1 = max(0, x-r), max(0, y-r)
        x2, y2 = min(img.shape[1], x+r), min(img.shape[0], y+r)
        bola_crop = img_rgb[y1:y2, x1:x2]
else:
    print("Bola tidak terdeteksi!")

plt.figure(figsize=(16, 8))

plt.subplot(2,4,1)
plt.imshow(img_rgb)
plt.title("1) Citra Asli")
plt.axis("off")

plt.subplot(2,4,2)
plt.imshow(gray, cmap="gray")
plt.title("2) Grayscale")
plt.axis("off")

plt.subplot(2,4,3)
plt.plot(hist, color="black")
plt.title("3) Histogram")

plt.subplot(2,4,4)
plt.imshow(gray_blur, cmap="gray")
plt.title("4) Blurring")
plt.axis("off")

plt.subplot(2,4,5)
plt.imshow(edges, cmap="gray")
plt.title("5) Deteksi Tepi")
plt.axis("off")

plt.subplot(2,4,6)
plt.imshow(img_hough)
plt.title("6) Hough Transform")
plt.axis("off")

plt.subplot(2,4,7)
plt.imshow(output_mask, cmap="gray")
plt.title("7) Hasil Segmentasi")
plt.axis("off")

if bola_crop is not None:
    plt.subplot(2,4,8)
    plt.imshow(bola_crop)
    plt.title("8) Cropping Bola")
    plt.axis("off")

plt.tight_layout()
plt.show()
