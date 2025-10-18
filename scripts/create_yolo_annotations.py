import os
import cv2
from facenet_pytorch import MTCNN
from tqdm import tqdm

mtcnn = MTCNN(keep_all=True)

src_dir = "data/raw_faces"
dst_img = "dataset/images/train"
dst_lbl = "dataset/labels/train"

os.makedirs(dst_img, exist_ok=True)
os.makedirs(dst_lbl, exist_ok=True)

def to_yolo_box(box, w, h):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2 / w
    cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return cx, cy, bw, bh

for root, _, files in os.walk(src_dir):
    for fname in tqdm(files, desc=f"Processing {root}"):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue

        img_path = os.path.join(root, fname)
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Gagal baca gambar: {img_path}")
            continue

        h, w = img.shape[:2]
        boxes, _ = mtcnn.detect(img)

        out_img = os.path.join(dst_img, os.path.basename(fname))
        out_txt = os.path.join(dst_lbl, os.path.splitext(os.path.basename(fname))[0] + ".txt")
        cv2.imwrite(out_img, img)

        if boxes is not None:
            with open(out_txt, "w") as f:
                for box in boxes:
                    cx, cy, bw, bh = to_yolo_box(box, w, h)
                    f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
        else:
            print(f"❌ Tidak ada wajah di {fname}")

print("\n✅ Anotasi YOLO selesai dibuat.")
