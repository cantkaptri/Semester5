# proses_5_gambar.py
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime
from math import pi
from skimage.measure import label, regionprops
from matplotlib.gridspec import GridSpec

IMAGE_LIST = [
    r"m_apel.png",      # (a)
    r"m_gincu.png",     # (b) 
    r"m_gadung.png",    # (c)
    r"m_golek.png",     # (d)
    r"m_manalagi.png",  # (e)
]
NAMES = ["apel", "gedong gincu", "gadung", "golek", "manalagi"]

MIN_AREA = 100          
THRESH   = 160          

OUT_DIR = Path("output"); OUT_DIR.mkdir(parents=True, exist_ok=True)
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
EXCEL_OUT = OUT_DIR / f"fiturbentuk_5gambar_{ts}.xlsx"
FIG_OUT   = OUT_DIR / f"Gambar_1_Ekstraksi_Bentuk_5_Mangga_{ts}.png"

DIRS = np.array([[1,0],[1,-1],[0,-1],[-1,-1],[-1,0],[-1,1],[0,1],[1,1]], dtype=int)

def step_code(p, q):
    d = np.sign(q - p).astype(int)
    for k, v in enumerate(DIRS):
        if (v[0]==d[0]) and (v[1]==d[1]):
            return k
    raise ValueError("arah tidak valid")

def segment_to_8moves(p, q):
    codes, cur = [], p.copy()
    while not np.array_equal(cur, q):
        d = np.sign(q - cur).astype(int)
        cur = cur + d
        codes.append(step_code(cur - d, cur))
    return codes

def chain_code_from_contour(contour):
    pts = contour[:, 0, :].astype(int)
    codes = []
    for i in range(len(pts)):
        p = pts[i]; q = pts[(i+1) % len(pts)]
        codes += segment_to_8moves(p, q)
    return codes

def perimeter_from_codes(codes):
    even = sum(1 for c in codes if c % 2 == 0)   
    odd  = len(codes) - even                     
    return even*1.0 + odd*np.sqrt(2.0)

def segment_with_blue(img_bgr, thresh=THRESH, min_area=MIN_AREA):
    """Segmentasi cepat di kanal biru < ambang; ambil komponen terbesar."""
    blue = img_bgr[:, :, 0]
    bw = (blue < thresh).astype(np.uint8)
    lab = label(bw, connectivity=2)
    if lab.max() == 0:
        return None, 0.0
    props = [p for p in regionprops(lab) if p.area >= min_area]
    if not props:
        return None, 0.0
    pmax = max(props, key=lambda r: r.area)
    roi = (lab == pmax.label).astype(np.uint8) * 255
    return roi, float(pmax.area)

rows = []
fig = plt.figure(figsize=(16, 6))
gs = GridSpec(nrows=2, ncols=5, figure=fig, height_ratios=[1, 1])

for idx, (path_str, nm) in enumerate(zip(IMAGE_LIST, NAMES)):
    path = Path(path_str)
    img = cv.imread(str(path)) if path.exists() else None

    if img is None:
        rows.append({"Filename": path.name, "Status": "file tidak ditemukan",
                     "Area": 0, "Perimeter": 0, "Factor_Bentuk": 0,
                     "Circularity": 0, "Chain_Len": 0})
        # panel kosong
        ax1 = fig.add_subplot(gs[0, idx]); ax1.axis("off")
        ax1.set_title(f"({chr(97+idx)}) {nm}\n(file tidak ditemukan)")
        ax2 = fig.add_subplot(gs[1, idx]); ax2.axis("off")
        continue

    # segmentasi & kontur
    roi, area_px = segment_with_blue(img)
    contours = [] if roi is None else cv.findContours(roi, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_NONE)[0]
    if not contours:
        rows.append({"Filename": path.name, "Status": "tidak tersegmentasi",
                     "Area": 0, "Perimeter": 0, "Factor_Bentuk": 0,
                     "Circularity": 0, "Chain_Len": 0})
    else:
        cnt = max(contours, key=cv.contourArea)
        codes = chain_code_from_contour(cnt)
        perim_px = perimeter_from_codes(codes)
        factor_bentuk = (perim_px**2) / area_px
        circularity   = 4*pi*area_px / (perim_px**2)

        rows.append({
            "Filename": path.name, "Status": "ok",
            "Area": area_px, "Perimeter": perim_px,
            "Factor_Bentuk": factor_bentuk, "Circularity": circularity,
            "Chain_Len": len(codes),
            "Chain_Sample(1..30)": " ".join(map(str, codes[:30]))
        })

    # --- baris atas: gambar asli
    ax1 = fig.add_subplot(gs[0, idx])
    ax1.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    ax1.set_title(f"({chr(97+idx)}) {nm}")
    ax1.axis("off")

    # --- baris bawah: kontur di atas mask + ringkas fitur
    ax2 = fig.add_subplot(gs[1, idx])
    if img is not None and roi is not None and len(contours) > 0:
        overlay = cv.cvtColor(roi, cv.COLOR_GRAY2BGR)
        cv.drawContours(overlay, [cnt], -1, (0,255,0), 2)
        ax2.imshow(cv.cvtColor(overlay, cv.COLOR_BGR2RGB))
        r = rows[-1]
        ax2.set_title(f"A={r['Area']:.0f}, P={r['Perimeter']:.1f}\n"
                      f"P²/A={r['Factor_Bentuk']:.2f}, Circ={r['Circularity']:.3f}")
    else:
        ax2.text(0.5, 0.5, "Tidak tersgm.", ha="center", va="center")
    ax2.axis("off")

plt.suptitle("Gambar 1. Varietas mangga: (a) apel, (b) gedong gincu, (c) gadung, (d) golek, (e) manalagi", y=0.99, fontsize=14, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(FIG_OUT, dpi=200)
plt.show()

# ====== SIMPAN TABEL ======
df = pd.DataFrame(rows)
df.to_excel(EXCEL_OUT, index=False)
print(f"Selesai. Gambar: {FIG_OUT}")
print(f"Tabel Excel: {EXCEL_OUT}")
print(df[["Filename","Status","Area","Perimeter","Factor_Bentuk","Circularity","Chain_Len"]])
