import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# === Baca & pra-proses ===
img = cv2.imread(r"cabai.png")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

blur = cv2.GaussianBlur(gray, (5,5), 0)
_, thresh_otsu = cv2.threshold(
    blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = np.ones((5,5), np.uint8)
thresh_otsu = cv2.morphologyEx(thresh_otsu, cv2.MORPH_CLOSE, kernel)

# (opsional) segmentasi merah via HSV – tidak dipakai untuk kontur utama
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
lower_red1 = np.array([0, 100, 100]);  upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([160, 100, 100]); upper_red2 = np.array([179, 255, 255])
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask_red = mask1 | mask2
thresh_hsv = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)

# pakai hasil Otsu sebagai mask utama
thresh = thresh_otsu

# === Kontur & fitur ===
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cnt = max(contours, key=cv2.contourArea)

directions = {
    (1,0): 0, (1,-1): 1, (0,-1): 2, (-1,-1): 3,
    (-1,0): 4, (-1,1): 5, (0,1): 6, (1,1): 7
}

def chain_code(contour):
    chain = []
    for i in range(len(contour) - 1):
        (x1, y1) = contour[i][0]
        (x2, y2) = contour[i+1][0]
        dx, dy = (x2 - x1, y2 - y1)
        if (dx, dy) in directions:
            chain.append(directions[(dx, dy)])
    return chain

chain = chain_code(cnt)
area = cv2.contourArea(cnt)
perimeter = cv2.arcLength(cnt, True)
S = (perimeter**2) / area

df = pd.DataFrame({
    "Area": [area],
    "Perimeter": [perimeter],
    "Faktor_Bentuk": [S],
    "Chain_Code_Panjang": [len(chain)],
    "Chain_Code_Sample": [",".join(map(str, chain[:50]))]
})
df.to_excel("fitur_bentuk2.xlsx", index=False)

print("=== Fitur Bentuk ===")
print(df)

# gambar kontur di atas mask
img_contour = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)
cv2.drawContours(img_contour, [cnt], -1, (0,255,0), 2)

# titik kontur (x,y)
all_points = cnt.reshape(-1, 2)

# === SATU FIGURE DENGAN GRID ===
fig = plt.figure(figsize=(14,8))
gs = GridSpec(nrows=2, ncols=3, figure=fig, height_ratios=[1, 1])

# (a) Gambar Asli
ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
ax1.set_title("(a) Gambar Asli"); ax1.axis("off")

# (b) Threshold
ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(thresh, cmap="gray")
ax2.set_title("(b) Hasil Threshold"); ax2.axis("off")

# (c) Kontur
ax3 = fig.add_subplot(gs[0, 2])
ax3.imshow(cv2.cvtColor(img_contour, cv2.COLOR_BGR2RGB))
ax3.set_title("(c) Kontur Objek"); ax3.axis("off")

# (d) Chain code – semua langkah
ax4 = fig.add_subplot(gs[1, 0])
ax4.imshow(cv2.cvtColor(img_contour, cv2.COLOR_BGR2RGB))
for i in range(len(all_points)-1):
    x1, y1 = all_points[i]; x2, y2 = all_points[i+1]
    ax4.arrow(x1, y1, x2-x1, y2-y1, head_width=3, head_length=3, color="blue", length_includes_head=True)
ax4.set_title("(d) Chain Code – semua langkah"); ax4.axis("off")

# (e) Chain code – sampling tiap 10 langkah
ax5 = fig.add_subplot(gs[1, 1])
ax5.imshow(cv2.cvtColor(img_contour, cv2.COLOR_BGR2RGB))
step = 10
for i in range(0, len(all_points)-step, step):
    x1, y1 = all_points[i]; x2, y2 = all_points[i+step]
    ax5.arrow(x1, y1, x2-x1, y2-y1, head_width=5, head_length=5, color="red", length_includes_head=True)
ax5.set_title("(e) Chain Code – sampling tiap 10 langkah"); ax5.axis("off")

# kotak kosong (biar grid rapi) + keterangan singkat
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")
ax6.text(0.0, 0.9, "Catatan:", fontsize=11, fontweight="bold", transform=ax6.transAxes)
ax6.text(0.0, 0.74, "- Fitur disimpan ke: fitur_bentuk2.xlsx", fontsize=10, transform=ax6.transAxes)
ax6.text(0.0, 0.60, f"- Area = {area:.0f}", fontsize=10, transform=ax6.transAxes)
ax6.text(0.0, 0.46, f"- Perimeter = {perimeter:.2f}", fontsize=10, transform=ax6.transAxes)
ax6.text(0.0, 0.32, f"- Faktor Bentuk (P^2/A) = {S:.2f}", fontsize=10, transform=ax6.transAxes)
ax6.text(0.0, 0.18, f"- Panjang Chain Code = {len(chain)}", fontsize=10, transform=ax6.transAxes)

plt.suptitle("Gambar 1. Ekstraksi Fitur Bentuk Cabai", y=0.98, fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("Gambar_1_Ekstraksi_Fitur_Bentuk.png", dpi=200)
plt.show()
