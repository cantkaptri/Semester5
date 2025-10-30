import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import matplotlib.pyplot as plt

root = Tk()
root.title("Edge Detection GUI")
root.geometry("950x500")
root.resizable(False, False)
root.configure(bg="#ECECEC")

img_path = None
original_img = None

def browse_image():
    global img_path, original_img
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")]
    )
    if file_path:
        img_path = file_path
        original_img = cv2.imread(img_path)
        show_image(original_img, panel_ori)
        lbl_status.config(text=f"Gambar dimuat: {file_path.split('/')[-1]}")

def show_image(cv_img, panel):
    rgb_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(rgb_img)
    img_pil = img_pil.resize((350, 350))
    img_tk = ImageTk.PhotoImage(img_pil)
    panel.configure(image=img_tk)
    panel.image = img_tk

def process_image():
    global original_img
    if original_img is None:
        messagebox.showwarning("Peringatan", "Silakan upload gambar terlebih dahulu!")
        return

    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)

    method = selected_method.get()
    if method == "sobel":
        edge = cv2.Sobel(gray, cv2.CV_64F, 1, 1, ksize=3)
        edge = cv2.convertScaleAbs(edge)
    elif method == "prewitt":
        kernelx = np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
        kernely = np.array([[1,1,1],[0,0,0],[-1,-1,-1]])
        x = cv2.filter2D(gray, -1, kernelx)
        y = cv2.filter2D(gray, -1, kernely)
        edge = x + y
    elif method == "canny":
        edge = cv2.Canny(gray, 100, 200)
    elif method == "roberts":
        kernelx = np.array([[1, 0], [0, -1]])
        kernely = np.array([[0, 1], [-1, 0]])
        x = cv2.filter2D(gray, -1, kernelx)
        y = cv2.filter2D(gray, -1, kernely)
        edge = cv2.convertScaleAbs(x + y)
    else:
        messagebox.showinfo("Info", "Pilih salah satu metode deteksi tepi.")
        return

    show_image(cv2.cvtColor(edge, cv2.COLOR_GRAY2BGR), panel_edge)
    lbl_status.config(text=f"Deteksi tepi selesai: {method.capitalize()}")

def reset_all():
    global img_path, original_img
    img_path = None
    original_img = None
    panel_ori.config(image="")
    panel_edge.config(image="")
    lbl_status.config(text="Sistem siap, silakan upload gambar.")

frame_left = Frame(root, bg="#ECECEC")
frame_left.pack(side=LEFT, fill=Y, padx=20, pady=20)

frame_right = Frame(root, bg="#ECECEC")
frame_right.pack(side=RIGHT, fill=BOTH, expand=True, padx=20, pady=20)

btn_upload = Button(frame_left, text="📂 Browse Image", command=browse_image, width=20, bg="#4CAF50", fg="white")
btn_upload.pack(pady=10)

Label(frame_left, text="Pilih Metode Deteksi:", bg="#ECECEC", font=("Poppins", 10, "bold")).pack(pady=5)

selected_method = StringVar(value="")
methods = [("Sobel", "sobel"), ("Prewitt", "prewitt"), ("Canny", "canny"), ("Robert", "roberts")]
for text, value in methods:
    Radiobutton(frame_left, text=text, variable=selected_method, value=value, bg="#ECECEC").pack(anchor=W)

btn_process = Button(frame_left, text="▶ Process", command=process_image, width=20, bg="#2196F3", fg="white")
btn_process.pack(pady=10)

btn_reset = Button(frame_left, text="🔄 Reset", command=reset_all, width=20, bg="#F44336", fg="white")
btn_reset.pack(pady=5)

lbl_status = Label(frame_left, text="Sistem siap, silakan upload gambar.", bg="#ECECEC", fg="gray")
lbl_status.pack(pady=20)

Label(frame_right, text="Citra Asli", bg="#ECECEC", font=("Poppins", 10, "bold")).grid(row=0, column=0)
Label(frame_right, text="Citra Hasil Deteksi Tepi", bg="#ECECEC", font=("Poppins", 10, "bold")).grid(row=0, column=1)

panel_ori = Label(frame_right, bg="white", width=350, height=350, relief="solid", bd=1)
panel_ori.grid(row=1, column=0, padx=10, pady=10)

panel_edge = Label(frame_right, bg="white", width=350, height=350, relief="solid", bd=1)
panel_edge.grid(row=1, column=1, padx=10, pady=10)

root.mainloop()
