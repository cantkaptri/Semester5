import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

image_path = r"matrix_image.csv"
output_path = r"outputSobel.xlsx"

sobel_x = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=float)

sobel_y = np.array([[-1, -2, -1],
                    [ 0,  0,  0],
                    [ 1,  2,  1]], dtype=float)

image = pd.read_csv(image_path, header=None).values.astype(np.float32)
R_image = image.copy()

print("Matriks citra dari CSV:")
print(R_image)

def convolution2d(image, kernel):
    m, n = kernel.shape
    y, x = image.shape
    pad = m // 2
    
    padded_img = np.pad(image, pad, mode='constant')
    output = np.zeros_like(image, dtype=np.float32)
    
    for i in range(y):
        for j in range(x):
            region = padded_img[i:i+m, j:j+n]
            value = np.sum(region * kernel)
            output[i, j] = value
    return output

output_x = convolution2d(R_image, sobel_x)
output_y = convolution2d(R_image, sobel_y)

output_sobel = np.sqrt(np.square(output_x) + np.square(output_y))

with pd.ExcelWriter(output_path, engine="openpyxl", mode="w") as writer:
    pd.DataFrame(R_image).to_excel(writer, sheet_name="Matrix image", index=False, header=False)
    pd.DataFrame(sobel_x).to_excel(writer, sheet_name="Kernel Sobel X", index=False, header=False)
    pd.DataFrame(sobel_y).to_excel(writer, sheet_name="Kernel Sobel Y", index=False, header=False)
    pd.DataFrame(output_x).to_excel(writer, sheet_name="Hasil Sobel X", index=False, header=False)
    pd.DataFrame(output_y).to_excel(writer, sheet_name="Hasil Sobel Y", index=False, header=False)
    pd.DataFrame(output_sobel).to_excel(writer, sheet_name="Hasil Sobel Gabungan", index=False, header=False)

print(f"\nHasil konvolusi disimpan ke: {os.path.abspath(output_path)}")

plt.figure(figsize=(14,6))

plt.subplot(1,4,1)
plt.imshow(R_image, cmap="gray")
plt.title("Citra Asli (CSV)")
plt.colorbar()

plt.subplot(1,4,2)
plt.imshow(output_x, cmap="gray")
plt.title("Hasil Sobel X (Tepi Vertikal)")
plt.colorbar()

plt.subplot(1,4,3)
plt.imshow(output_y, cmap="gray")
plt.title("Hasil Sobel Y (Tepi Horizontal)")
plt.colorbar()

plt.subplot(1,4,4)
plt.imshow(output_sobel, cmap="gray")
plt.title("Hasil Sobel Gabungan")
plt.colorbar()

plt.tight_layout()
plt.show()
