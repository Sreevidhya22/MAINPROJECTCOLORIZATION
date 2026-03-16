import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import os
from tkinter.ttk import Progressbar

# =========================
# Load Model
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROTOTXT = os.path.join(BASE_DIR, "model/colorization_deploy_v2.prototxt")
POINTS = os.path.join(BASE_DIR, "model/pts_in_hull.npy")
MODEL = os.path.join(BASE_DIR, "model/colorization_release_v2.caffemodel")

net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
pts = np.load(POINTS)

class8 = net.getLayerId("class8_ab")
conv8 = net.getLayerId("conv8_313_rh")
pts = pts.transpose().reshape(2, 313, 1, 1)
net.getLayer(class8).blobs = [pts.astype("float32")]
net.getLayer(conv8).blobs = [np.full([1, 313], 2.606, dtype="float32")]

current_colorized = None
last_output_file = None
selected_video_for_compression = None

# =========================
# Colorization Function
# =========================
def colorize(image):
    scaled = image.astype("float32") / 255.0
    lab = cv2.cvtColor(scaled, cv2.COLOR_BGR2LAB)
    resized = cv2.resize(lab, (224, 224))
    L = cv2.split(resized)[0]
    L -= 50
    net.setInput(cv2.dnn.blobFromImage(L))
    ab = net.forward()[0].transpose((1, 2, 0))
    ab = cv2.resize(ab, (image.shape[1], image.shape[0]))
    L = cv2.split(lab)[0]
    colorized = np.concatenate((L[:, :, np.newaxis], ab), axis=2)
    colorized = cv2.cvtColor(colorized, cv2.COLOR_LAB2BGR)
    colorized = np.clip(colorized, 0, 1)
    return (255 * colorized).astype("uint8")

# =========================
# File Selection
# =========================
def colorize_file():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return
    if file_path.lower().endswith((".mp4",".avi",".mov",".mkv",".flv",".wmv")):
        colorize_video(file_path)
    else:
        colorize_image_file(file_path)

# =========================
# Image Colorization
# =========================
def colorize_image_file(file_path):
    global current_colorized,last_output_file
    image = cv2.imread(file_path)
    colorized = colorize(image)
    current_colorized = colorized
    last_output_file = "colorized_image.jpg"
    cv2.imwrite(last_output_file,colorized)
    display_original(image)
    display_colorized(colorized)
    status_var.set("Image colourised")
    app.update_idletasks()

# =========================
# Video Colorization with Preview
# =========================
def display_image_in_label(frame, label):
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(img)
    img.thumbnail((500,500))
    img_tk = ImageTk.PhotoImage(img)
    label.config(image=img_tk)
    label.image = img_tk

def colorize_video(file_path):
    global last_output_file
    status_var.set("Processing video...")
    app.update_idletasks()

    cap = cv2.VideoCapture(file_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_count = 0

    output_file = "colorized_video.mp4"
    last_output_file = output_file
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

    preview = tk.Toplevel(app)
    preview.title("Video Colorization Preview")
    preview.geometry("1200x600")
    preview.configure(bg="black")

    container = tk.Frame(preview, bg="black")
    container.pack(fill="both", expand=True)

    left_frame = tk.Frame(container, bg="black")
    left_frame.pack(side="left", expand=True, fill="both")
    right_frame = tk.Frame(container, bg="black")
    right_frame.pack(side="right", expand=True, fill="both")

    tk.Label(left_frame, text="Original Video", font=("Segoe UI",16,"bold"),
             bg="black", fg="white").pack(pady=10)
    tk.Label(right_frame, text="Colorized Video", font=("Segoe UI",16,"bold"),
             bg="black", fg="white").pack(pady=10)

    left_label = tk.Label(left_frame, bg="black")
    left_label.pack(expand=True)
    right_label = tk.Label(right_frame, bg="black")
    right_label.pack(expand=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        colorized_frame = colorize(frame)
        out.write(colorized_frame)
        display_image_in_label(frame, left_label)
        display_image_in_label(colorized_frame, right_label)

        percent = int((frame_count / total_frames) * 100)
        progress["value"] = percent
        status_var.set(f"Colorizing video... {percent}%")

        preview.update()        # ⭐ IMPORTANT FIX
        app.update_idletasks()

    cap.release()
    out.release()
    progress["value"] = 100
    status_var.set("Video colorization completed")
    messagebox.showinfo("Success", "Video colorization finished")

# =========================
# Save Output with Extension Fix
# =========================
def save_colourised():
    global last_output_file
    if last_output_file is None:
        messagebox.showwarning("Warning","No file to save.")
        return

    ext = os.path.splitext(last_output_file)[1]
    save_path = filedialog.asksaveasfilename(defaultextension=ext)
    if not save_path.lower().endswith(ext):
        save_path += ext

    os.replace(last_output_file,save_path)
    status_var.set("Saved successfully")
    messagebox.showinfo("Saved","File saved successfully.")
    app.update_idletasks()

# =========================
# Image Compression
# =========================
def compress_image():
    global current_colorized
    if current_colorized is None:
        messagebox.showwarning("Warning","No image available")
        return
    target = size_entry.get()
    if target == "":
        messagebox.showwarning("Warning","Enter target size")
        return
    try:
        unit = size_unit.get()
        if unit == "KB":
            target_bytes = float(target) * 1024
        else:
            target_bytes = float(target) * 1024 * 1024
    except:
        messagebox.showerror("Error","Invalid size")
        return

    save_path = filedialog.asksaveasfilename(defaultextension=".jpg")
    if not save_path:
        return
    status_var.set("Compressing image...")
    app.update_idletasks()

    quality = 95
    while quality > 5:
        cv2.imwrite(save_path, current_colorized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        size = os.path.getsize(save_path)
        percent = min(int((target_bytes / size) * 100), 100)
        progress["value"] = percent
        status_var.set(f"Compressing image... {percent}%")
        app.update_idletasks()
        if size <= target_bytes:
            break
        quality -= 5

    progress["value"] = 100
    status_var.set("Image compression completed")
    messagebox.showinfo("Success","Image compressed successfully")

# =========================
# Video Compression
# =========================
def select_video_for_compression():
    global selected_video_for_compression, current_colorized
    file_type = filetype_combo.get()
    if "Image" in file_type:
        file_path = filedialog.askopenfilename(filetypes=[("Image Files","*.jpg *.jpeg *.png")])
        if file_path:
            image = cv2.imread(file_path)
            current_colorized = image
            file_entry.delete(0, tk.END)
            file_entry.insert(0, file_path)
    else:
        file_path = filedialog.askopenfilename(filetypes=[("Video Files","*.mp4 *.avi *.mov *.mkv")])
        if file_path:
            selected_video_for_compression = file_path
            file_entry.delete(0, tk.END)
            file_entry.insert(0, file_path)

def start_compression():
    global selected_video_for_compression
    if current_colorized is not None and not selected_video_for_compression:
        compress_image()
        return
    if not selected_video_for_compression:
        messagebox.showwarning("Warning", "Please select a video")
        return
    target = size_entry.get()
    if target == "":
        messagebox.showwarning("Warning", "Enter target size")
        return
    try:
        target_mb = float(target)
    except:
        messagebox.showerror("Error", "Invalid size")
        return

    save_path = filedialog.asksaveasfilename(defaultextension=".mp4")
    if not save_path.lower().endswith(".mp4"):
        save_path += ".mp4"

    status_var.set("Compressing video...")
    app.update_idletasks()

    cap = cv2.VideoCapture(selected_video_for_compression)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Estimate compression scale
    file_size = os.path.getsize(selected_video_for_compression) / (1024*1024)
    compression_ratio = min(target_mb / file_size, 1.0)
    scale = compression_ratio ** 0.5
    new_w = max(1,int(width*scale))
    new_h = max(1,int(height*scale))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(save_path, fourcc, fps, (new_w,new_h))

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        frame_resized = cv2.resize(frame, (new_w,new_h))
        out.write(frame_resized)
        percent = int((frame_count / total_frames) * 100)
        progress["value"] = percent
        status_var.set(f"Compressing video... {percent}%")
        app.update_idletasks()

    cap.release()
    out.release()
    progress["value"] = 100
    status_var.set("Video compression completed")
    messagebox.showinfo("Success","Video compression finished")

# =========================
# GUI Setup
# =========================
app = tk.Tk()
app.title(" Image & Video Colorizer")
app.geometry("1200x700")
app.configure(bg="#37bdd1")

FONT_TITLE=("Segoe UI",26,"bold")
FONT_BUTTON=("Segoe UI",12,"bold")
PRIMARY="#3a7ff6"
SUCCESS="#2ecc71"
CARD="#2a2a2a"

def show_main():
    compressor_frame.pack_forget()
    main_frame.pack(fill="both", expand=True)

def show_compressor():
    main_frame.pack_forget()
    compressor_frame.pack(fill="both", expand=True)

def close_app():
    app.destroy()

# =========================
# Main Screen
# =========================
main_frame = tk.Frame(app,bg="#5eccd0")
main_frame.pack(fill="both",expand=True)
title=tk.Label(main_frame,text="Image & Video Colorizer System", font=FONT_TITLE,bg="#30cad8",fg="white")
title.pack(pady=25)
card=tk.Frame(main_frame,bg=CARD)
card.pack(pady=10,ipadx=20,ipady=20)

def create_button(parent,text,command,color):
    return tk.Button(parent,text=text,command=command,font=FONT_BUTTON,bg=color,fg="white",bd=0,width=20,height=2,cursor="hand2")

button_frame=tk.Frame(card,bg=CARD)
button_frame.pack(pady=10)

create_button(button_frame,"Select Image / Video",colorize_file,PRIMARY).grid(row=0,column=0,padx=10,pady=10)
create_button(button_frame,"Save Colourised",save_colourised,SUCCESS).grid(row=0,column=1,padx=10,pady=10)
create_button(button_frame,"Compressor",show_compressor,"#9b59b6").grid(row=0,column=2,padx=10,pady=10)
create_button(button_frame,"Close",close_app,"#e74c3c").grid(row=1,column=1,padx=10,pady=10)

image_frame=tk.Frame(main_frame,bg="#38D1DC")
image_frame.pack(pady=30)
original_label=tk.Label(image_frame,bg="#38D1DC")
original_label.pack(side=tk.LEFT,padx=30)
colorized_label=tk.Label(image_frame,bg="#38D1DC")
colorized_label.pack(side=tk.LEFT,padx=30)

# =========================
# Compressor Screen
# =========================
compressor_frame = tk.Frame(app,bg="#38D1DC")
title2=tk.Label(compressor_frame,text="File Compressor", font=("Segoe UI",24,"bold"),bg="#1e1e1e",fg="white")
title2.pack(pady=40)
card2 = tk.Frame(compressor_frame,bg="#38D1DC")
card2.pack(pady=20,ipadx=30,ipady=30)

tk.Label(card2,text="File Type", bg="#38D1DC",fg="white", font=("Segoe UI",12)).grid(row=0,column=0,padx=10,pady=10)
filetype_combo = ttk.Combobox(card2, values=["Image (JPG/PNG)", "MP4", "AVI", "MOV"], width=18)
filetype_combo.grid(row=0,column=1)
filetype_combo.current(0)

tk.Label(card2,text="Target Size", bg="#38D1DC",fg="white", font=("Segoe UI",12)).grid(row=1,column=0,padx=10,pady=10)
size_entry = tk.Entry(card2,width=18)
size_entry.grid(row=1,column=1)
size_unit = ttk.Combobox(card2, values=["KB","MB"], width=5)
size_unit.grid(row=1,column=2)
size_unit.current(1)
file_entry = tk.Entry(card2,width=40)
file_entry.grid(row=2,column=0,columnspan=3,pady=15)

select_btn = tk.Button(card2,text="Select File", command=select_video_for_compression, bg="#3498db", fg="white", width=15)
select_btn.grid(row=3,column=0,pady=10)

start_btn = tk.Button(card2,text="Start Compression", command=start_compression, bg="#2ecc71", fg="white", width=20, height=2)
start_btn.grid(row=4,column=0,columnspan=3,pady=20)

tk.Button(compressor_frame,text="← Back", command=show_main, bg="#e74c3c", fg="white", width=10).pack(pady=20)

# =========================
# Status Bar
# =========================
status_var=tk.StringVar()
status_var.set("Ready")
status_bar=tk.Label(app,textvariable=status_var,bg="#111", fg="white",anchor="w",font=("Segoe UI",10))
status_bar.pack(fill="x",side="bottom")

progress = Progressbar(card2, orient="horizontal", length=300, mode="determinate")
progress.grid(row=7, column=0, pady=10)

# =========================
# Display Functions
# =========================
def display_original(image):
    img=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    img=Image.fromarray(img)
    img.thumbnail((500,500))
    img=ImageTk.PhotoImage(img)
    original_label.config(image=img)
    original_label.image=img

def display_colorized(image):
    img=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    img=Image.fromarray(img)
    img.thumbnail((500,500))
    img=ImageTk.PhotoImage(img)
    colorized_label.config(image=img)
    colorized_label.image=img

app.mainloop()