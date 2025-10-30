import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog
from PIL import Image, ImageTk

# ------------------- Fungsi untuk load gambar -------------------
def select_image():
    global img, img_rgb, panelA, panelB

    path = filedialog.askopenfilename()
    if len(path) > 0:
        img = cv2.imread(path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Tampilkan gambar sebelum
        image = Image.fromarray(img_rgb)
        image = image.resize((250, 250))
        image = ImageTk.PhotoImage(image)

        panelA.config(image=image)
        panelA.image = image

        panelB.config(image="")  # kosongkan panelB dulu


# ------------------- Fungsi untuk remove background -------------------
def remove_bg():
    global img, img_rgb, panelB

    if img is None:
        return

    # Konversi ke HSV
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Rentang warna hijau
    lower = np.array([25, 40, 40])
    upper = np.array([90, 255, 255])

    # Masking berdasarkan range
    mask = cv2.inRange(hsv, lower, upper)

    # Hasil segmentasi: objek hijau dipertahankan
    result = cv2.bitwise_and(img_rgb, img_rgb, mask=mask)

    # Tampilkan hasil sesudah
    image = Image.fromarray(result)
    image = image.resize((250, 250))
    image = ImageTk.PhotoImage(image)

    panelB.config(image=image)
    panelB.image = image



# ------------------- GUI Tkinter -------------------
root = Tk()
root.title("Segmentasi Citra - Background Removal")

btn1 = Button(root, text="Select Image", command=select_image)
btn1.grid(row=0, column=0, padx=10, pady=10)

btn2 = Button(root, text="Remove Background", command=remove_bg)
btn2.grid(row=1, column=0, padx=10, pady=10)

Label(root, text="Sebelum").grid(row=0, column=1)
Label(root, text="Sesudah").grid(row=0, column=2)

panelA = Label(root)
panelA.grid(row=1, column=1)

panelB = Label(root)
panelB.grid(row=1, column=2)

img = None
img_rgb = None

root.mainloop()
