# LaptopMate — AI Laptop Recommendation System

LaptopMate adalah proyek Sistem Rekomendasi Laptop berbasis AI yang dibuat untuk membantu pengguna memilih laptop terbaik berdasarkan kebutuhan penggunaan dan anggaran.

## 🔥 Ringkasan Proyek

LaptopMate menggunakan backend Flask dengan model TF-IDF untuk menilai kesamaan spesifikasi laptop terhadap kategori penggunaan berikut:

- Gaming
- Editing
- Coding
- Office
- AI Training

Model merekomendasikan laptop yang paling relevan dari dataset `laptop_price_dataset.csv` berdasarkan pengolahan teks fitur spesifikasi.

## 🎯 Fitur Utama

- Rekomendasi laptop dengan filter budget
- Kategori penggunaan yang disesuaikan: Gaming, Editing, Coding, Office, AI Training
- API sederhana untuk integrasi frontend atau aplikasi lain
- Statistik dataset melalui endpoint `/stats`
- Slideshow laptop unggulan per kategori
- Frontend statis `laptopku.html` untuk demo antarmuka

## 📁 Struktur Proyek

```
.
├── app.py                   # Backend Flask dan logika rekomendasi
├── laptopku.html            # Frontend statis untuk demo UI
├── laptop_price_dataset.csv # Dataset utama laptop
├── notebook.ipynb           # Notebook eksplorasi dan pelatihan model
├── requirements.txt         # Daftar dependency Python
├── README.md                # Dokumentasi proyek
├── .gitignore               # File dan folder yang diabaikan Git
└── model/
    ├── processed_df.csv     # Data terproses untuk inferensi
    ├── tfidf_matrix.pkl     # Matriks TF-IDF hasil pelatihan
    ├── tfidf_vectorizer.pkl # Vectorizer TF-IDF
    └── scaler.pkl           # (Opsional) artefak skala data
```

## 💻 Instalasi

Jalankan perintah berikut di terminal:

```bash
cd "d:\Perkuliahan\Semester 4\Praktikum Artificial Intelegence\Tugas AKhirrr"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

> Catatan: Jika kamu tidak menggunakan virtual environment, cukup jalankan `pip install -r requirements.txt`.

## 🚀 Menjalankan Aplikasi

```bash
python app.py
```

Lalu buka browser di:

```
http://localhost:5000
```

## 🧠 Bagaimana Sistem Bekerja

1. `app.py` membaca dataset laptop dari `laptop_price_dataset.csv`
2. Fitur teks dibangun dari spesifikasi laptop: CPU, GPU, RAM, penyimpanan, OS, dan kategori
3. TF-IDF digunakan untuk mengubah teks fitur menjadi vektor
4. Cosine similarity menghitung kemiripan antara query kategori dan setiap laptop
5. Laptop dengan skor tertinggi dikembalikan sebagai rekomendasi

## 🧪 Endpoint API

### `POST /recommend`

Body JSON:

```json
{
  "usage": "Gaming",
  "budget": 1500,
  "top_n": 6
}
```

Response contoh:

```json
{
  "results": [
    {
      "company": "Dell",
      "product": "G5 15",
      "type": "Gaming",
      "gpu": "Nvidia GTX",
      "ram": 16,
      "memory": "512GB SSD",
      "cpu": "Intel i7",
      "freq": 2.6,
      "screen": 15.6,
      "res": "1920x1080",
      "weight": 2.5,
      "os": "Windows",
      "price": 1450.0,
      "similarity": 0.8792,
      "tagline": "Dominasi setiap frame."
    }
  ],
  "count": 1,
  "usage": "Gaming",
  "budget": 1500
}
```

### `GET /stats`

Mengembalikan statistik dataset, meliputi distribusi merk, tipe laptop, GPU, RAM, dan ringkasan harga.

### `GET /slideshow/<category>`

Contoh:

```
GET /slideshow/Gaming
```

Mengembalikan 6 laptop unggulan untuk kategori tersebut tanpa filter budget.

### `GET /categories`

Mengembalikan daftar kategori yang tersedia.

## 📊 Dataset dan Pra-pemrosesan

Dataset utama adalah `laptop_price_dataset.csv`. Proses pra-pemrosesan yang dilakukan meliputi:

- Ekstraksi kapasitas penyimpanan dalam GB
- Deteksi SSD atau HDD dari field `Memory`
- Pemberian tag GPU berdasarkan kelas performa
- Pembuatan teks fitur komposit untuk TF-IDF

Hasil pra-pemrosesan disimpan di `model/processed_df.csv` agar inference berjalan lebih cepat.

## 🔧 Pengembangan dan Perbaikan

Beberapa ide untuk dikembangkan:

- Tambahkan filter ekstra: ukuran layar, berat, webcam, dan konektivitas
- Gunakan model rekomendasi berbasis pembelajaran mesin yang lebih kompleks
- Tambahkan autentikasi pengguna dan preferensi personal
- Buat halaman frontend interaktif dengan React atau Vue
- Deploy ke Heroku, Railway, atau platform Flask lainnya

## 📝 Catatan Penting

- `app.py` sudah menyertakan logika fallback untuk membangun model otomatis jika artefak model belum tersedia
- Jika data berubah, jalankan ulang notebook atau reboot aplikasi agar model rebuild
- Frontend saat ini disajikan lewat `laptopku.html` sebagai demo UI statis

## 📌 Lisensi

Proyek ini dapat digunakan untuk belajar dan demo.

## 👨‍💻 Tentang Pembuat

Proyek ini dibuat oleh Muhammad Rizky Pramadhana Lubis. Cocok untuk tugas akhir atau portofolio yang menampilkan kemampuan AI dan web development sederhana.

---

## English Summary

**LaptopMate** is an AI-powered laptop recommendation system built with Flask and TF-IDF. It supports category-based recommendation, budget filtering, and a simple API for integration.

Key elements:

- `app.py`: Flask backend
- `laptopku.html`: static demo frontend
- `laptop_price_dataset.csv`: laptop dataset
- `model/`: saved TF-IDF artifacts

Run the app with `python app.py` and visit `http://localhost:5000`.

---

If you want, I can also help add a GitHub repository description, topics, and a project badge section.