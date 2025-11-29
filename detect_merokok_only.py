import cv2
import torch
import os
import sys

# ============================
# KONFIGURASI
# ============================
YOLO_DIR = os.path.join(os.getcwd(), "yolov5")  # folder YOLOv5 lokal
MODEL_PATH = os.path.join("runs", "train", "deteksi_merokok3", "weights", "best.pt")
CONF_THRES = 0.4
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ============================
# LOAD YOLOv5 MODEL LANGSUNG
# ============================
if YOLO_DIR not in sys.path:
    sys.path.append(YOLO_DIR)

from models.common import DetectMultiBackend
from utils.datasets import LoadStreams
from utils.general import non_max_suppression, scale_boxes
from utils.torch_utils import select_device

print(f"📦 Memuat model YOLOv5n lokal dari: {MODEL_PATH}")

device = select_device(DEVICE)
model = DetectMultiBackend(MODEL_PATH, device=device, dnn=False, data=None, fp16=False)
stride, names, pt = model.stride, model.names, model.pt

# ============================
# AKTIFKAN KAMERA
# ============================
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Kamera tidak ditemukan.")
    sys.exit()

print("✅ Kamera aktif — hanya akan menampilkan hasil jika 'merokok' terdeteksi.")
print("Tekan [ESC] untuk keluar.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Gagal membaca frame.")
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img).to(device)
    img = img.permute(2, 0, 1).float()
    img /= 255.0
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # Prediksi
    pred = model(img, augment=False, visualize=False)
    pred = non_max_suppression(pred, CONF_THRES, 0.45, None, False)

    # Filter hanya kelas "merokok"
    for det in pred:
        if len(det):
            det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], frame.shape).round()

            for *xyxy, conf, cls in reversed(det):
                class_name = names[int(cls)]
                if class_name.lower() == "merokok" and conf > CONF_THRES:
                    x1, y1, x2, y2 = map(int, xyxy)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"Merokok ({conf:.2f})", (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.imshow("Deteksi Merokok 🚬", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        print("🚪 Keluar dari deteksi.")
        break

cap.release()
cv2.destroyAllWindows()
