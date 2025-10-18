import torch
import pickle
import cv2
import numpy as np
import io
import asyncio
import requests
from facenet_pytorch import MTCNN, InceptionResnetV1
from telegram import Bot

# ======== Konfigurasi Telegram =========
TELEGRAM_TOKEN = '8248054965:AAEqX8En4O_ZP3mqYrmMQa6fn4iO0YgL7Bo'
CHAT_ID = '7589479089'
bot = Bot(token=TELEGRAM_TOKEN)

# ======== Konfigurasi Kamera iPhone =========
# Pastikan ini bisa dibuka di browser PC (harus menampilkan video langsung)
CAMERA_URL = "http://192.168.100.187:8081/video"

# ======== Setup AI Model =========
device = 'cuda' if torch.cuda.is_available() else 'cpu'
mtcnn = MTCNN(keep_all=True, device=device)
model = InceptionResnetV1(pretrained='vggface2').eval().to(device)

# ======== Load database embedding =========
with open('faces_db/face_embeddings1.pkl', 'rb') as f:
    db = pickle.load(f)

# ======== Fungsi pengenalan wajah =========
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

# ======== Fungsi kirim ke Telegram =========
async def kirim_ke_telegram(frame, names):
    _, buffer = cv2.imencode('.jpg', frame)
    io_buf = io.BytesIO(buffer)
    text = "👀 Deteksi Wajah:\n" + "\n".join([f"- {n}" for n in names])
    await bot.send_photo(chat_id=CHAT_ID, photo=io_buf, caption=text)

# ======== Generator MJPEG stream dari iPhone =========
def get_mjpeg_stream(url):
    print(f"🔗 Menghubungkan ke kamera iPhone di: {url}")
    try:
        stream = requests.get(url, stream=True, timeout=10)
        bytes_data = b''
        for chunk in stream.iter_content(chunk_size=1024):
            bytes_data += chunk
            a = bytes_data.find(b'\xff\xd8')
            b = bytes_data.find(b'\xff\xd9')
            if a != -1 and b != -1:
                jpg = bytes_data[a:b+2]
                bytes_data = bytes_data[b+2:]
                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    yield frame
    except Exception as e:
        print(f"❌ Gagal membuka stream: {e}")
        yield None

# ======== Jalankan Deteksi Wajah Live =========
async def main():
    print("🚀 Mulai deteksi wajah dari kamera iPhone...")
    sent_names = set()

    for frame in get_mjpeg_stream(CAMERA_URL):
        if frame is None:
            print("⚠️ Tidak ada frame diterima.")
            await asyncio.sleep(0.5)
            continue

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = mtcnn(img_rgb)
        boxes, _ = mtcnn.detect(img_rgb)

        if faces is not None and boxes is not None:
            names = recognize(faces)
            for box, name in zip(boxes, names):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, name, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            detected_now = set(names) - sent_names
            if detected_now:
                await kirim_ke_telegram(frame, detected_now)
                sent_names.update(detected_now)

        cv2.imshow("📱 Live Kamera iPhone - Deteksi Wajah", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("👋 Keluar dari deteksi.")
            break

    cv2.destroyAllWindows()

# Jalankan event loop utama
if __name__ == "__main__":
    asyncio.run(main())
