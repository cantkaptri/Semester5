import cv2
import numpy as np
import os
import pandas as pd

def remove_bg(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    masked = cv2.bitwise_and(img, img, mask=mask)
    return masked

def hitung_glcm(gray):
    tinggi, lebar = gray.shape
    GLCM0 = np.zeros((256, 256))
    GLCM45 = np.zeros((256, 256))
    GLCM90 = np.zeros((256, 256))
    GLCM135 = np.zeros((256, 256))
    total0 = total45 = total90 = total135 = 0

    for y in range(1, tinggi-1):
        for x in range(1, lebar-1):
            a = gray[y, x]

            b = gray[y, x+1]
            GLCM0[a, b] += 1
            total0 += 1

            b = gray[y-1, x+1]
            GLCM45[a, b] += 1
            total45 += 1

            b = gray[y-1, x]
            GLCM90[a, b] += 1
            total90 += 1

            b = gray[y-1, x-1]
            GLCM135[a, b] += 1
            total135 += 1

    GLCM0 /= total0
    GLCM45 /= total45
    GLCM90 /= total90
    GLCM135 /= total135

    return GLCM0, GLCM45, GLCM90, GLCM135

def hitung_fitur(GLCM):
    asm = 0
    idm = 0
    kontras = 0
    korelasi = 0

    px = np.sum(GLCM, axis=1)
    py = np.sum(GLCM, axis=0)
    meanx = np.sum(np.arange(256) * px)
    meany = np.sum(np.arange(256) * py)
    stdx = np.sqrt(np.sum(((np.arange(256) - meanx)**2) * px))
    stdy = np.sqrt(np.sum(((np.arange(256) - meany)**2) * py))

    for a in range(256):
        for b in range(256):
            asm += (GLCM[a, b] ** 2)
            idm += GLCM[a, b] / (1 + (a - b) ** 2)
            kontras += ((a - b) ** 2) * GLCM[a, b]
            if stdx > 0 and stdy > 0:
                korelasi += ((a - meanx) * (b - meany) * GLCM[a, b]) / (stdx * stdy)

    return asm, idm, kontras, korelasi

folder = r'C:\Users\canti\Downloads\Bawang merah-20251028T065834Z-1-001\Bawang merah'  
fitur_post = []

for filename in os.listdir(folder):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        path = os.path.join(folder, filename)
        gambar = cv2.imread(path)
        gambar = cv2.resize(gambar, (400, 400))
        gambar = remove_bg(gambar)

        red = gambar[:, :, 2]
        green = gambar[:, :, 1]
        blue = gambar[:, :, 0]
        warna_red = np.mean(red)
        warna_green = np.mean(green)
        warna_blue = np.mean(blue)

        gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

        G0, G45, G90, G135 = hitung_glcm(gray)
        asm0, idm0, kontras0, korelasi0 = hitung_fitur(G0)
        asm45, idm45, kontras45, korelasi45 = hitung_fitur(G45)
        asm90, idm90, kontras90, korelasi90 = hitung_fitur(G90)
        asm135, idm135, kontras135, korelasi135 = hitung_fitur(G135)

        fitur = [
            warna_red, warna_green, warna_blue,
            asm0, idm0, kontras0, korelasi0,
            asm45, idm45, kontras45, korelasi45,
            asm90, idm90, kontras90, korelasi90,
            asm135, idm135, kontras135, korelasi135
        ]
        fitur_post.append(fitur)

columns = [
    'Warna_Red', 'Warna_Green', 'Warna_Blue',
    'G0_ASM', 'G0_IDM', 'G0_Kontras', 'G0_Korelasi',
    'G45_ASM', 'G45_IDM', 'G45_Kontras', 'G45_Korelasi',
    'G90_ASM', 'G90_IDM', 'G90_Kontras', 'G90_Korelasi',
    'G135_ASM', 'G135_IDM', 'G135_Kontras', 'G135_Korelasi'
]

df = pd.DataFrame(fitur_post, columns=columns)
df.to_excel('data_latih.xlsx', index=False)

print("✅ Ekstraksi fitur selesai! File tersimpan sebagai data_latih.xlsx")
