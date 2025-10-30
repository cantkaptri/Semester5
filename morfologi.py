import cv2
import numpy as np
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from skimage.morphology import disk, diamond, square, rectangle, erosion, dilation
from skimage import img_as_ubyte
from skimage.filters import threshold_otsu

class MorphApp:
    def __init__(self, master):
        self.master = master
        master.title("Morphological Operations")

        self.op_var = IntVar(value=1)  
        self.se_var = IntVar(value=1)  
        self.R = IntVar(value=1)
        self.img_gray = None
        self.img_bw = None

        Button(master, text="Browse Image", command=self.browse_image).grid(row=0, column=0, columnspan=2)
        Button(master, text="Process", command=self.process_image).grid(row=1, column=0)
        Button(master, text="Reset", command=self.reset).grid(row=1, column=1)

        Radiobutton(master, text="Erode", variable=self.op_var, value=1).grid(row=2, column=0)
        Radiobutton(master, text="Dilate", variable=self.op_var, value=2).grid(row=2, column=1)

        Radiobutton(master, text="Disk", variable=self.se_var, value=1).grid(row=3, column=0)
        Radiobutton(master, text="Diamond", variable=self.se_var, value=2).grid(row=3, column=1)
        Radiobutton(master, text="Square", variable=self.se_var, value=3).grid(row=4, column=0)
        Radiobutton(master, text="Line 45°", variable=self.se_var, value=4).grid(row=4, column=1)

        Label(master, text="R:").grid(row=5, column=0)
        Entry(master, textvariable=self.R).grid(row=5, column=1)

        self.canvases = []
        for i in range(4):
            c = Canvas(master, width=200, height=200)
            c.grid(row=6+i//2, column=i%2)
            self.canvases.append(c)

    def browse_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return
        img = cv2.imread(file_path)
        if img is None:
            messagebox.showerror("Error", "Cannot open image.")
            return

        if len(img.shape) == 2:  
            self.img_gray = img
        else:
            self.img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        thresh = threshold_otsu(self.img_gray)
        self.img_bw = img_as_ubyte(self.img_gray > thresh)

        self.show_image(self.img_gray, self.canvases[0], "Grayscale Image")
        self.show_image(self.img_bw, self.canvases[1], "Binary Image")

    def process_image(self):
        if self.img_gray is None or self.img_bw is None:
            messagebox.showwarning("Warning", "No image loaded")
            return

        R = self.R.get()
        se_type = self.se_var.get()
        if se_type == 1:
            se = disk(R)
        elif se_type == 2:
            se = diamond(R)
        elif se_type == 3:
            se = square(R)
        elif se_type == 4:
            se = rectangle(1, R)  

        op_type = self.op_var.get()
        if op_type == 1:
            morph_gray = erosion(self.img_gray, se)
            morph_bw = erosion(self.img_bw, se)
        else:
            morph_gray = dilation(self.img_gray, se)
            morph_bw = dilation(self.img_bw, se)

        self.show_image(morph_gray, self.canvases[2], "Morph Gray")
        self.show_image(morph_bw, self.canvases[3], "Morph BW")

    def reset(self):
        for c in self.canvases:
            c.delete("all")
        self.R.set(1)
        self.op_var.set(1)
        self.se_var.set(1)
        self.img_gray = None
        self.img_bw = None

    def show_image(self, img, canvas, title=""):
        img = img_as_ubyte(img)
        im = Image.fromarray(img)
        if len(im.getbands()) == 1:
            im = im.convert("L")
        im = im.resize((200, 200))
        imgtk = ImageTk.PhotoImage(image=im)
        canvas.image = imgtk
        canvas.create_image(0, 0, anchor=NW, image=imgtk)
        canvas.create_text(100, 10, text=title, fill="red")

if __name__ == "__main__":
    root = Tk()
    app = MorphApp(root)
    root.mainloop()