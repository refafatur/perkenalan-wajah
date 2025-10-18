import torch
import pickle
import cv2
import numpy as np
from facenet_pytorch import MTCNN, InceptionResnetV1

# Setup device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(keep_all=True, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# Load database embedding
with open('faces_db/face_embeddings.pkl', 'rb') as f:
    db = pickle.load(f)

# Fungsi untuk mengenali wajah berdasarkan embedding
def recognize(face_tensor):
    with torch.no_grad():
        emb = model(face_tensor.to(device)).cpu().numpy()
    names = []
    for e in emb:
        min_dist, name = float('inf'), "Unknown"
        for person, ref_emb in db.items():
            dist = np.linalg.norm(e - ref_emb)
            if dist < min_dist:
                min_dist, name = dist, person
        names.append(name if min_dist < 0.9 else "Unknown")
    return names

# Inisialisasi webcam
cap = cv2.VideoCapture(0)
print("Tekan 'q' untuk keluar")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Deteksi banyak wajah
    faces = mtcnn(img_rgb)
    boxes, _ = mtcnn.detect(img_rgb)

    if faces is not None and boxes is not None:
        names = recognize(faces)

        for box, name in zip(boxes, names):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, name, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Pengenalan Wajah", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()