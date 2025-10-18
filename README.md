# 🧠 Face Recognition dengan Telegram Bot

Proyek ini adalah sistem **pengenalan wajah (Face Recognition)** berbasis **Facenet-PyTorch** yang mampu mendeteksi wajah secara realtime menggunakan kamera laptop atau kamera HP, lalu mengirimkan hasil deteksi ke **Telegram Bot** secara otomatis.

---

## 📂 Struktur Folder

Deteksi/
│
├── datasets/
│ └── wajah/
│ └── <nama_orang>/
│ └── *.jpg
│
├── faces_db/
│ └── face_embeddings.pkl # Database wajah hasil embedding
│
├── models/
│
├── scripts/
│ ├── collect_images.py # Mengambil dataset wajah dari kamera
│ ├── split_train_val.py # Membagi data training dan validation
│ ├── create_yolo_annotations.py # (Opsional) Untuk anotasi YOLO
│ ├── build_embeddings.py # Membuat database wajah (embedding)
│ ├── infer.py # Deteksi wajah via webcam
│ ├── infer-hp.py # Deteksi wajah via kamera HP
│ ├── infer-bot.py # Deteksi wajah + kirim hasil ke Telegram
│
└── venv/ # Virtual environment Python


---

## ⚙️ Persiapan Awal

### 1️⃣ Aktifkan Virtual Environment
```bash
venv\Scripts\activate

### instalasi
pip install torch torchvision facenet-pytorch opencv-python numpy python-telegram-bot

🚀 Langkah-Langkah Jalankan Proyek
# 1️⃣ Kumpulkan Gambar Wajah

Gunakan script berikut untuk mengambil dataset wajah dari kamera laptop.

python scripts/collect_images.py

➡️ Masukkan nama orang (contoh: Refa), lalu arahkan wajah ke kamera.
Gambar otomatis disimpan di:

datasets/wajah/<nama_orang>/


# 2️⃣ Bagi Dataset Menjadi Train dan Validation
python scripts/split_train_val.py


Hasilnya:

datasets/train/<nama_orang>/
datasets/val/<nama_orang>/


# 3️⃣ (Opsional) Buat Anotasi YOLO

Jika proyekmu juga memerlukan YOLO:

python scripts/create_yolo_annotations.py

# 4️⃣ Bangun Database Wajah (Embeddings)

Script ini akan membaca semua gambar dari dataset dan membangun file database wajah berbentuk vektor numerik.

python scripts/build_embeddings.py


Hasilnya akan tersimpan di:

faces_db/face_embeddings.pkl

# 5️⃣ Uji Deteksi Wajah
🔹 Jalankan Deteksi dari Webcam Laptop:
python scripts/infer.py


🔹 Jalankan Deteksi dari Kamera HP (IP Webcam):
python scripts/infer-hp.py


Pastikan URL kamera HP sudah benar, contoh:
http://192.168.100.187:8081/video

6️⃣ Uji Bot Telegram

Sebelum dijalankan bersama deteksi wajah, uji dulu apakah bot Telegram berfungsi.

Buat file bernama test_telegram.py:

from telegram import Bot
import asyncio

BOT_TOKEN = "ISI_TOKEN_BOT_KAMU"
CHAT_ID = "ISI_CHAT_ID_KAMU"

async def test():
    bot = Bot(token=BOT_TOKEN)
    await bot.send_message(chat_id=CHAT_ID, text="✅ Bot Telegram Berhasil Dihubungkan!")

asyncio.run(test())


Jalankan:

python test_telegram.py


✅ Jika pesan muncul di Telegram → berarti bot sudah terhubung dengan benar.

7️⃣ Jalankan Deteksi Wajah + Kirim ke Telegram

Setelah semua siap, jalankan:

python scripts/infer-bot.py


Fungsinya:

Mendeteksi wajah secara realtime.

Menampilkan hasil deteksi di jendela OpenCV.

Mengirim hasil foto + nama orang ke Telegram otomatis.

⚡ Penjelasan Alur Kerja

collect_images.py → Ambil gambar wajah dari kamera dan simpan.

build_embeddings.py → Bangun database wajah dari dataset.

infer-bot.py → Jalankan pengenalan wajah dan kirim ke Telegram.

🧩 Troubleshooting
Masalah	Penyebab	Solusi
InvalidToken	Token bot salah	Cek kembali BOT_TOKEN dari @BotFather
Chat not found	Belum kirim pesan pertama ke bot	Kirim "Halo" ke bot di Telegram dulu
Kamera tidak terbuka	Kamera dipakai app lain	Tutup aplikasi kamera lain dulu
Tidak kirim ke Telegram	Bot belum punya izin	Pastikan CHAT_ID benar, bisa dicek pakai @userinfobot