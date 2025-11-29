import torch
import cv2
import numpy as np
from pathlib import Path

# ==========================
# 🔧 Pengaturan Awal
# ==========================
model_path = r'C:\Users\refafatur\Deteksi\merokok\yolov5\runs\train\deteksi_merokok3\weights\best.pt'
source = 1               # 0 = kamera laptop, 1 = kamera eksternal
conf_threshold = 0.5     # Confidence threshold

# ==========================
# 🔹 Load model YOLOv5n custom
# ==========================
model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path, force_reload=False)
model.conf = conf_threshold

# Ambil nama kelas
names = model.names

# ==========================
# 🔹 Buka Kamera
# ==========================
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    print("❌ Kamera tidak ditemukan. Coba ganti source (0 atau 1).")
    exit()

print("✅ Kamera aktif. Tekan 'q' untuk keluar.")

# ==========================
# 🔹 Loop Deteksi
# ==========================
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Tidak bisa membaca frame dari kamera.")
        break

    # Deteksi dengan YOLO
    results = model(frame)
    det = results.pandas().xyxy[0]  # hasil dalam bentuk DataFrame

    # Loop setiap deteksi
    for i in range(len(det)):
        x1, y1, x2, y2, conf, cls = (
            int(det.iloc[i, 0]),
            int(det.iloc[i, 1]),
            int(det.iloc[i, 2]),
            int(det.iloc[i, 3]),
            float(det.iloc[i, 4]),
            int(det.iloc[i, 5]),
        )

        class_name = names[cls]
        label = f"{class_name} {conf:.2f}"

        # Tentukan warna berdasarkan kelas
        if class_name == "merokok":
            color = (0, 0, 255)  # 🔴 Merah
        elif class_name == "tidak_merokok":
            color = (0, 255, 0)  # 🟢 Hijau
        else:
            color = (255, 255, 255)  # ⚪ Default

        # Gambar kotak deteksi
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
        )

    # Tampilkan hasil
    cv2.imshow("Deteksi Merokok (YOLOv5n)", frame)

    # Tekan 'q' untuk keluar
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("🛑 Deteksi selesai.")