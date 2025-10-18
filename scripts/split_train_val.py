import os, shutil, random

src_img = "dataset/images/train"
src_lbl = "dataset/labels/train"
dst_img = "dataset/images/val"
dst_lbl = "dataset/labels/val"

os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_lbl, exist_ok=True)

files = [f for f in os.listdir(src_img) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
val_count = max(1, int(0.2 * len(files)))

for f in random.sample(files, val_count):
    shutil.move(os.path.join(src_img, f), os.path.join(dst_img, f))
    lbl_name = os.path.splitext(f)[0] + ".txt"
    if os.path.exists(os.path.join(src_lbl, lbl_name)):
        shutil.move(os.path.join(src_lbl, lbl_name), os.path.join(dst_lbl, lbl_name))

print("✅ Dataset dibagi: sebagian data dipindah ke folder val.")
