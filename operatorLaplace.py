import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

#Citra buatan 8x8 (nilai sederhana)
citra = np.array([
     [12, 25, 40, 33, 28, 15],
    [18, 30, 45, 38, 35, 20],
    [22, 29, 50, 46, 40, 25],
    [26, 33, 55, 52, 42, 30],
    [20, 28, 48, 44, 39, 27],
    [15, 23, 42, 40, 35, 22]
])
laplace_kernel = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
])
#Konvolusi (stride default = 1)
laplace_result = convolve2d(citra, laplace_kernel, mode='valid')

# Tambahkan stride manual
stride = 2  # ubah sesuai kebutuhan (misal 2, 3, dst)
laplace_stride = laplace_result[::stride, ::stride]

#Fungsi bantu: tampilkan heatmap + nilai piksel
def show_heatmap_gray(data, title):
    plt.imshow(data, cmap='gray')
    plt.title(title)
    plt.colorbar()
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = 'white' if data[i, j] < np.max(data)/2 else 'black'
            plt.text(j, i, f"{data[i, j]:.1f}", color=color,
                     ha='center', va='center', fontsize=8, weight='bold')
    plt.axis('off')

# Visualisasi hasil
plt.figure(figsize=(10, 5))

plt.subplot(1, 3, 1)
show_heatmap_gray(citra, "Citra Asli (8x8)")

plt.subplot(1, 3, 2)
show_heatmap_gray(laplace_result, "Laplace (Stride = 1)")

plt.subplot(1, 3, 3)
show_heatmap_gray(laplace_stride, f"Laplace (Stride = {stride})")

plt.tight_layout()
plt.show()

# Cetak hasil numerik
print("=== Citra Asli (8x8) ===")
print(citra)
print("\n=== Hasil Laplace (Stride 1) ===")
print(laplace_result)
print(f"\n=== Hasil Laplace (Stride {stride}) ===")
print(laplace_stride)