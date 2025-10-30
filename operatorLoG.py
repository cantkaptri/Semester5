import numpy as np
from scipy.signal import convolve2d
import matplotlib.pyplot as plt

citra = np.array([
    [10, 20, 30, 40, 50, 60, 70, 80],
    [15, 25, 35, 45, 55, 65, 75, 85],
    [20, 30, 40, 50, 60, 70, 80, 90],
    [25, 35, 45, 55, 65, 75, 85, 95],
    [30, 40, 50, 60, 70, 80, 90, 100],
    [35, 45, 55, 65, 75, 85, 95, 105],
    [40, 50, 60, 70, 80, 90, 100, 110],
    [45, 55, 65, 75, 85, 95, 105, 115]
])
log_kernel = np.array([
    [0,  0, -1,  0,  0],
    [0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [0, -1, -2, -1,  0],
    [0,  0, -1,  0,  0]
])
log_result = convolve2d(citra, log_kernel, mode='valid')

plt.figure(figsize=(8, 3))
plt.subplot(1, 2, 1)
plt.imshow(citra, cmap='gray')
plt.title("Citra Asli")

plt.subplot(1, 2, 2)
plt.imshow(log_result, cmap='gray')
plt.title("Hasil Operator LoG")

plt.show()