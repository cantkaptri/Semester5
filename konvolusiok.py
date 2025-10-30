import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

image_path = r"matrix_image.csv"
output_path = r"outputRobert.xlsx"

robert = np.array([[-1, 0],
                   [ 0, 1]], dtype=float)

image = pd.read_csv(image_path, header=None).values.astype(np.float32)

R_image = image.copy()

print("Matriks citra dari CSV:")
print(R_image)
print("\nKernel Robert:")
print(robert)

def convolution2d(image, kernel):
    m, n = kernel.shape
    y, x = image.shape
    pad = m // 2
    
    padded_img = np.pad(image, pad, mode='constant')
    output = np.zeros_like(image, dtype=np.float32)
    
    kernel_sum = np.sum(kernel)
    for i in range(y):
        for j in range(x):
            region = padded_img[i:i+m, j:j+n]
            value = np.sum(region * kernel)
            if kernel_sum != 0:
                value /= kernel_sum  
            output[i, j] = value
    return output

output_matrix = convolution2d(R_image, robert)

with pd.ExcelWriter(output_path, engine="openpyxl", mode="w") as writer:
    pd.DataFrame(R_image).to_excel(writer, sheet_name="Matrix image", index=False, header=False)
    pd.DataFrame(robert).to_excel(writer, sheet_name="Kernel", index=False, header=False)
    pd.DataFrame(output_matrix).to_excel(writer, sheet_name="Hasil Konvolusi", index=False, header=False)

print(f"\nHasil konvolusi disimpan ke: {os.path.abspath(output_path)}")

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(R_image, cmap="gray")
plt.title("Citra Asli (CSV)")
plt.colorbar()

plt.subplot(1,2,2)
plt.imshow(output_matrix, cmap="gray")
plt.title("Hasil Konvolusi (Robert)")
plt.colorbar()

plt.tight_layout()
plt.show()