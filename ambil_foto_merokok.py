import cv2
import os

# ==========================================
# Konfigurasi Folder Output
# ==========================================
base_dir = "data/foto"
kelas = ["merokok", "tidak"]

# Buat folder jika belum ada
for k in kelas:
    os.makedirs(os.path.join(base_dir, k), exist_ok=True)

# ==========================================
# Pilih Mode
# ==========================================
print("Pilih mode pengambilan foto:")
print("1. Merokok")
print("2. Tidak Merokok")
mode = input("Masukkan pilihan (1/2): ")

if mode == "1":
    label = "merokok"
elif mode == "2":
    label = "tidak"
else:
    print("Pilihan tidak valid.")
    exit()

output_folder = os.path.join(base_dir, label)
print(f"\n📷 Mode aktif: {label.upper()}")
print(f"📂 Menyimpan ke: {output_folder}")
print("Tekan [S] untuk menyimpan foto, [ESC] untuk keluar.\n")

# ==========================================
# Buka Kamera
# ==========================================
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Kamera tidak ditemukan.")
    exit()

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Gagal membaca frame dari kamera.")
        break

    # Tampilkan preview kamera
    # Preview kamera tanpa teks
    cv2.imshow("Ambil Foto Dataset", frame)

    key = cv2.waitKey(1) & 0xFF

    # Tekan 'S' untuk menyimpan
    if key == ord('s') or key == ord('S'):
        filename = os.path.join(output_folder, f"{label}_{count:03d}.jpg")
        cv2.imwrite(filename, frame)
        print(f"✅ Foto disimpan: {filename}")
        count += 1

    # Tekan ESC untuk keluar
    elif key == 27:
        print("🚪 Keluar dari program.")
        break

# Tutup kamera dan jendela
cap.release()
cv2.destroyAllWindows()
