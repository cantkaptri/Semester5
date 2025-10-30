# proses_4_naga_glcm.py (versi diperbarui)
import os, sys, subprocess
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.measure import label, regionprops
from skimage.feature import graycomatrix, graycoprops
from matplotlib.gridspec import GridSpec
from shutil import which

# ====== DAFTAR GAMBAR & NAMA PANEL ======
IMAGE_LIST = [
    r"nagahijau.png",        # (a)
    r"nagahijaumerah.png",   # (b)
    r"nagakuningmerah.png",  # (c)
    r"nagamerah.png",        # (d)
]
NAMES = ["buah naga 1", "buah naga 2", "buah naga 3", "buah naga 4"]

MIN_AREA = 100          # buang noise kecil
THRESH   = 160          # ambang kanal biru (BGR channel 0)
GLCM_LEVELS   = 256     # 0..255
GLCM_DISTANCE = 1
ANGLES_RAD = np.deg2rad([0, 45, 90, 135])

# ====== OUTPUT (langsung ke workspace / VS Code) ======
EXCEL_OUT = Path("ekstraksitekstur.xlsx")               # nama tetap di root workspace
FIG_OUT   = Path("Gambar_1_Tekstur_BuahNaga.png")       # file figur tanpa timestamp

# ====== UTIL ======
def to_gray_u8(img_bgr):
    gray = cv.cvtColor(img_bgr, cv.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()
    return gray if gray.dtype == np.uint8 else cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)

def _largest_component_mask(bw01, min_area=MIN_AREA):
    lab = label(bw01.astype(np.uint8), connectivity=2)
    props = [p for p in regionprops(lab) if p.area >= min_area]
    if not props:
        return None, None, 0.0
    pmax = max(props, key=lambda r: r.area)
    mask = (lab == pmax.label).astype(np.uint8) * 255
    y0, x0, y1, x1 = pmax.bbox  # (min_row, min_col, max_row, max_col)
    return mask, (y0, y1, x0, x1), float(pmax.area)

def segment_with_blue(img_bgr, thresh=THRESH, min_area=MIN_AREA):
    """Segmen cepat: kanal biru < ambang. Ada morfologi & fallback Otsu bila gagal."""
    blue = img_bgr[:, :, 0]
    bw01 = (blue < thresh).astype(np.uint8)
    # tutup lubang kecil
    bw01 = cv.morphologyEx(bw01, cv.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)
    mask, bbox, area_px = _largest_component_mask(bw01, min_area=min_area)
    if mask is not None:
        return mask, bbox, area_px

    gray = to_gray_u8(img_bgr)
    _, bw = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)
    mask, bbox, area_px = _largest_component_mask((bw > 0).astype(np.uint8), min_area=min_area)
    return mask, bbox, area_px

def find_contours(mask):
    """Compat OpenCV 3/4."""
    ret = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    contours = ret[0] if len(ret) == 2 else ret[1]
    return contours

def glcm_features(gray_u8, mask=None):
    """Hitung GLCM pada ROI; jika mask ada, piksel luar ROI diset 0 agar tak ikut tekstur objek."""
    if mask is not None:
        gray_u8 = gray_u8.copy()
        gray_u8[mask == 0] = 0
    glcm = graycomatrix(
        gray_u8, distances=[GLCM_DISTANCE], angles=ANGLES_RAD,
        levels=GLCM_LEVELS, symmetric=True, normed=True
    )
    asm   = graycoprops(glcm, "ASM")[0]
    cont  = graycoprops(glcm, "contrast")[0]
    homo  = graycoprops(glcm, "homogeneity")[0]  # IDM
    corr  = graycoprops(glcm, "correlation")[0]
    # Entropy manual
    P = glcm[:, :, 0, :]
    with np.errstate(divide='ignore', invalid='ignore'):
        logP = np.log(P); logP[np.isneginf(logP)] = 0.0
    entr = -(P * logP).sum(axis=(0, 1))
    return asm, cont, homo, entr, corr  # masing-masing (4,)

def _find_code_cli():
    """Cari VS Code CLI (code/cmd) di PATH atau lokasi umum Windows."""
    p = which("code")
    if p:
        return p
    candidates = [
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\bin\code.cmd"),
        os.path.expandvars(r"%USERPROFILE%\AppData\Local\Programs\Microsoft VS Code\bin\code.cmd"),
        r"C:\Program Files\Microsoft VS Code\bin\code.cmd",
        r"C:\Program Files (x86)\Microsoft VS Code\bin\code.cmd",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def open_file(path: Path):
    """Buka file: coba VS Code; jika tak ada/ gagal, buka pakai app default OS."""
    cli = _find_code_cli()
    if cli:
        try:
            subprocess.run([cli, str(path)], check=False)
            return
        except Exception:
            pass  # fallback
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception as e:
        print(f"Gagal membuka {path}: {e}")

rows = []
fig = plt.figure(figsize=(14, 6))
gs = GridSpec(nrows=2, ncols=4, figure=fig, height_ratios=[1, 1])

for idx, (path_str, nm) in enumerate(zip(IMAGE_LIST, NAMES)):
    path = Path(path_str)
    img = cv.imread(str(path)) if path.exists() else None

    ax1 = fig.add_subplot(gs[0, idx])
    if img is None:
        ax1.axis("off"); ax1.set_title(f"({chr(97+idx)}) {nm}\n(file tidak ditemukan)")
        rows.append({"File": path.name, "Status": "file tidak ditemukan"})
        ax2 = fig.add_subplot(gs[1, idx]); ax2.axis("off")
        continue

    ax1.imshow(cv.cvtColor(img, cv.COLOR_BGR2RGB))
    ax1.set_title(f"({chr(97+idx)}) {nm}")
    ax1.axis("off")

    # Segmentasi untuk ROI
    mask, bbox, area_px = segment_with_blue(img)
    ax2 = fig.add_subplot(gs[1, idx])
    if mask is None:
        ax2.axis("off"); ax2.set_title("Tidak tersegmentasi")
        rows.append({"File": path.name, "Status": "tidak tersegmentasi"})
        continue

    y0, y1, x0, x1 = bbox
    gray = to_gray_u8(img)
    crop = gray[y0:y1, x0:x1]
    crop_mask = mask[y0:y1, x0:x1]

    # Fitur GLCM pada ROI
    asm, cont, homo, entr, corr = glcm_features(crop, mask=crop_mask)

    # Ringkas (rata-rata 4 arah)
    mean_vals = {
        "ASM": np.mean(asm), "Kontras": np.mean(cont),
        "IDM": np.mean(homo), "Entropy": np.mean(entr),
        "Korelasi": np.mean(corr)
    }

    # Overlay ROI + kontur
    overlay = cv.cvtColor(mask, cv.COLOR_GRAY2BGR)
    cnts = find_contours(mask)
    if cnts:
        cv.drawContours(overlay, [max(cnts, key=cv.contourArea)], -1, (0,255,0), 2)
    ax2.imshow(cv.cvtColor(overlay, cv.COLOR_BGR2RGB)); ax2.axis("off")
    ax2.set_title(
        f"ASM={mean_vals['ASM']:.4f}, Ctr={mean_vals['Kontras']:.2f}\n"
        f"IDM={mean_vals['IDM']:.4f}, Ent={mean_vals['Entropy']:.2f}, Corr={mean_vals['Korelasi']:.4f}"
    )

    # simpan ke tabel (detail per arah + rata2)
    arah = ["G0","G45","G90","G135"]
    for i, a in enumerate(arah):
        rows.append({
            "File": path.name, "Arah": a, "Status":"ok",
            "ASM": asm[i], "Kontras": cont[i], "IDM": homo[i],
            "Entropy": entr[i], "Korelasi": corr[i],
            "Area(px)": area_px
        })
    rows.append({
        "File": path.name, "Arah": "Rata2", "Status":"ok",
        "ASM": mean_vals["ASM"], "Kontras": mean_vals["Kontras"],
        "IDM": mean_vals["IDM"], "Entropy": mean_vals["Entropy"],
        "Korelasi": mean_vals["Korelasi"], "Area(px)": area_px
    })

plt.suptitle(
    "Gambar 1. Buah naga: (a–d) foto asli, (bawah) ROI + ringkas fitur tekstur (GLCM rata-rata)",
    y=0.99, fontsize=13, fontweight="bold"
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(FIG_OUT, dpi=200)
plt.show()

# ====== SIMPAN TABEL ======
df = pd.DataFrame(rows)
try:
    df.to_excel(EXCEL_OUT, index=False)
except PermissionError:
    # Jika file Excel sedang terbuka, simpan sebagai CSV
    alt = Path("ekstraksitekstur_backup.csv")
    df.to_csv(alt, index=False)
    print(f"Excel sedang dipakai, disimpan sebagai CSV: {alt.resolve()}")

print(f"Selesai. Gambar: {FIG_OUT.resolve()}")
print(f"Tabel Excel: {EXCEL_OUT.resolve()}")

# Auto-open: VS Code jika ada, jika tidak pakai app default OS
open_file(FIG_OUT)
open_file(EXCEL_OUT)
