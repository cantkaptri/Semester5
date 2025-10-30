import cv2
import mediapipe as mp
import os
import numpy as np

# === Konfigurasi folder ===
BASE_DIR = "dataset_raw"
OUTPUT_DIR = "dataset_segmented"

os.makedirs(os.path.join(OUTPUT_DIR, "close_eyes"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "open_eyes"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "yawn"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "no_yawn"), exist_ok=True)

# === Face Mesh setup ===
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True)

# === Landmark ===
LEFT_EYE_CORE = [33, 133, 160, 159, 158, 144, 145, 153]
MOUTH_CORE = [61, 291, 0, 17, 78, 308, 13, 14]


# === Fungsi Crop ===
def crop_eye_left(image, landmarks, margin_x=40, margin_y=30):
    h, w, _ = image.shape
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE_CORE]
    x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
    x_min, x_max = max(min(x_coords) - margin_x, 0), min(max(x_coords) + margin_x, w)
    y_min, y_max = max(min(y_coords) - margin_y, 0), min(max(y_coords) + margin_y, h)
    crop = image[y_min:y_max, x_min:x_max]
    return crop if crop.size > 0 else None


def crop_mouth(image, landmarks, margin_x=35, margin_y=40):
    h, w, _ = image.shape
    points = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH_CORE]
    x_coords, y_coords = [p[0] for p in points], [p[1] for p in points]
    x_min, x_max = max(min(x_coords) - margin_x, 0), min(max(x_coords) + margin_x, w)
    y_min, y_max = max(min(y_coords) - margin_y, 0), min(max(y_coords) + margin_y, h)
    crop = image[y_min:y_max, x_min:x_max]
    return crop if crop.size > 0 else None


# === Denoise + Contrast ===
def denoise_image(image):
    denoised = cv2.bilateralFilter(image, d=5, sigmaColor=25, sigmaSpace=25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_OPEN, kernel)
    denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
    return denoised


def enhance_contrast(image):
    clahe = cv2.createCLAHE(clipLimit=1.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(image)
    return enhanced


def process_image(img, size=(96, 96)):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = denoise_image(gray)
    enhanced = enhance_contrast(denoised)
    resized = cv2.resize(enhanced, size, interpolation=cv2.INTER_AREA)
    return resized


# === Augmentasi Lengkap ===
def augment_image(img, base_name, save_dir):
    h, w = img.shape

    # ===== ROTASI (2 arah) =====
    for angle in [-8, 8]:
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1)
        rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        cv2.imwrite(os.path.join(save_dir, f"{base_name}_rot{angle:+d}.jpg"), rotated)

    # ===== FLIP =====
    flipped = cv2.flip(img, 1)
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_flip.jpg"), flipped)

    # ===== BRIGHTNESS =====
    brightness_levels = [
        ("low", 0.8, -15),
        ("mid", 1.0, 0),
        ("hi", 1.2, 15)
    ]
    for label, alpha, beta in brightness_levels:
        bright = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        cv2.imwrite(os.path.join(save_dir, f"{base_name}_bright_{label}.jpg"), bright)

    # ===== BLUR =====
    blur_types = [
        ("soft", (3, 3)),
        ("med", (5, 5))
    ]
    for label, kernel in blur_types:
        blurred = cv2.GaussianBlur(img, kernel, 0)
        cv2.imwrite(os.path.join(save_dir, f"{base_name}_blur_{label}.jpg"), blurred)

    # ===== NOISE =====
    noise = np.random.normal(0, 5, img.shape).astype(np.float32)
    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_noise.jpg"), noisy)


# === Proses Folder ===
def process_folder(folder_name):
    input_path = os.path.join(BASE_DIR, folder_name)
    for file in os.listdir(input_path):
        if not file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(input_path, file)
        image = cv2.imread(img_path)
        if image is None:
            continue

        results = face_mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.multi_face_landmarks:
            print(f"❌ Wajah tidak terdeteksi: {file}")
            continue

        landmarks = results.multi_face_landmarks[0].landmark
        base_name = os.path.splitext(file)[0]

        # ===== Microsleep (mata tertutup) =====
        if folder_name == "microsleep":
            left_eye = crop_eye_left(image, landmarks)
            if left_eye is not None:
                eye_img = process_image(left_eye)
                base_path = os.path.join(OUTPUT_DIR, "close_eyes")
                cv2.imwrite(os.path.join(base_path, f"{base_name}.jpg"), eye_img)
                augment_image(eye_img, base_name, base_path)
                print(f"👁️ {file} → close_eyes + augmentasi lengkap")

        # ===== Yawning (mulut terbuka) =====
        elif folder_name == "yawning":
            mouth = crop_mouth(image, landmarks)
            if mouth is not None:
                mouth_img = process_image(mouth)
                base_path = os.path.join(OUTPUT_DIR, "yawn")
                cv2.imwrite(os.path.join(base_path, f"{base_name}.jpg"), mouth_img)
                augment_image(mouth_img, base_name, base_path)
                print(f"👄 {file} → yawn + augmentasi lengkap")

        # ===== Normal =====
        elif folder_name == "normal":
            left_eye = crop_eye_left(image, landmarks)
            mouth = crop_mouth(image, landmarks)

            if left_eye is not None:
                eye_img = process_image(left_eye)
                base_path = os.path.join(OUTPUT_DIR, "open_eyes")
                cv2.imwrite(os.path.join(base_path, f"{base_name}.jpg"), eye_img)
                augment_image(eye_img, base_name, base_path)

            if mouth is not None:
                mouth_img = process_image(mouth)
                base_path = os.path.join(OUTPUT_DIR, "no_yawn")
                cv2.imwrite(os.path.join(base_path, f"{base_name}.jpg"), mouth_img)
                augment_image(mouth_img, base_name, base_path)

            print(f"✅ {file} → open_eyes & no_yawn + augmentasi lengkap")


# === Jalankan Semua Folder ===
for folder in ["microsleep", "yawning", "normal"]:
    process_folder(folder)

print("🎯 Segmentasi + augmentasi lengkap (rotasi 2 + flip) selesai!")