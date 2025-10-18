import os
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
import numpy as np
import pickle
import cv2
from tqdm import tqdm

device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(keep_all=False, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

faces_root = 'data/raw_faces'
os.makedirs("faces_db", exist_ok=True)

db = {}

for person in os.listdir(faces_root):
    pdir = os.path.join(faces_root, person)
    if not os.path.isdir(pdir):
        continue

    embeddings = []
    print(f"\n🔍 Memproses folder: {person}")

    for f in tqdm(os.listdir(pdir), desc=f"  {person}"):
        img_path = os.path.join(pdir, f)
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Gagal baca gambar: {img_path}")
            continue

        img_rgb = img[:, :, ::-1]
        face = mtcnn(img_rgb)
        if face is None:
            continue

        face = face.unsqueeze(0).to(device)
        with torch.no_grad():
            emb = model(face).cpu().numpy()[0]
        embeddings.append(emb)

    if embeddings:
        db[person] = np.stack(embeddings)
        print(f"✅ {person}: {len(embeddings)} wajah terdeteksi")

db_mean = {p: v.mean(axis=0) for p, v in db.items()}
with open('faces_db/face_embeddings1.pkl', 'wb') as f:
    pickle.dump(db_mean, f)

print(f"\n✅ Selesai! Total identitas tersimpan: {len(db_mean)}")
print("📁 File disimpan di: faces_db/face_embeddings1.pkl")
