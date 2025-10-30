import numpy as np
import matplotlib.pyplot as plt

# Citra grayscale 6x6 (nilai acak)
I = np.array([
    [12, 25, 40, 33, 28, 15],
    [18, 30, 45, 38, 35, 20],
    [22, 29, 50, 46, 40, 25],
    [26, 33, 55, 52, 42, 30],
    [20, 28, 48, 44, 39, 27],
    [15, 23, 42, 40, 35, 22]
], dtype=np.float32)

# Fungsi konvolusi manual dengan stride
def conv2d(image, kernel, stride=1):
    k = kernel.shape[0]                           # ukuran kernel (misal 2x2 → k=2)
    out_h = (image.shape[0] - k) // stride + 1    # tinggi hasil konvolusi
    out_w = (image.shape[1] - k) // stride + 1    # lebar hasil konvolusi
    output = np.zeros((out_h, out_w))             # buat matriks kosong untuk hasil

    # lakukan pergeseran kernel sesuai stride
    for i in range(0, image.shape[0] - k + 1, stride):
        for j in range(0, image.shape[1] - k + 1, stride):
            region = image[i:i+k, j:j+k]          # potong bagian citra sesuai ukuran kernel
            output[i//stride, j//stride] = np.sum(region * kernel)  # kalikan dan jumlahkan
    return output

# Operator Gradien (Sobel sederhana 2x2)
Gx = np.array([[-1, 1],
               [-1, 1]], dtype=np.float32)        # deteksi tepi arah horizontal (kiri-kanan)

Gy = np.array([[-1, -1],
               [1,  1]], dtype=np.float32)        # deteksi tepi arah vertikal (atas-bawah)

stride = 2  
grad_x = conv2d(I, Gx, stride=stride)             # hasil gradien arah X
grad_y = conv2d(I, Gy, stride=stride)             # hasil gradien arah Y

# hitung besar gradien gabungan
grad_mag = np.sqrt(grad_x**2 + grad_y**2)

# Fungsi bantu: heatmap grayscale dengan angka
def show_heatmap_gray(data, title):
    plt.imshow(data, cmap='gray')
    plt.title(title)
    plt.colorbar()
    # tampilkan nilai piksel
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = 'white' if data[i, j] < np.max(data)/2 else 'black'
            plt.text(j, i, f"{data[i, j]:.1f}", color=color,
                     ha='center', va='center', fontsize=9, weight='bold')
    plt.axis('off')

# Visualisasi hasil
plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
show_heatmap_gray(I, "Citra Asli (6x6)")

plt.subplot(1, 2, 2)
show_heatmap_gray(grad_mag, f"Gradien Magnitudo (stride={stride})")

plt.tight_layout()
plt.show()

# Cetak hasil numerik
print("=== Citra Asli ===")
print(I)
print(f"\n=== Gradien Magnitudo (stride={stride}) ===")
print(grad_mag)