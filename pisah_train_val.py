import os
import random
import shutil

# ==========================================
# KONFIGURASI
# ==========================================
base_dir = "datasets/images"
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "val")

# Rasio pembagian (misal 20% untuk validation)
val_ratio = 0.2

# Buat folder val kalau belum ada
os.makedirs(val_dir, exist_ok=True)

# ==========================================
# Ambil semua gambar di folder train
# ==========================================
all_images = [f for f in os.listdir(train_dir)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

random.shuffle(all_images)
val_count = int(len(all_images) * val_ratio)
val_images = all_images[:val_count]

print(f"Total gambar di train: {len(all_images)}")
print(f"Memindahkan {val_count} gambar ke folder val...\n")

# ==========================================
# Pindahkan sebagian gambar ke val
# ==========================================
for img in val_images:
    src_path = os.path.join(train_dir, img)
    dst_path = os.path.join(val_dir, img)
    shutil.move(src_path, dst_path)
    print(f"✅ {img} dipindahkan ke val")

print("\n🎯 Pemisahan selesai!")
print(f"Train tersisa: {len(all_images) - val_count}")
print(f"Val total: {val_count}")