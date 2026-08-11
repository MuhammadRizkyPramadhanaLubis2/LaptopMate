# LaptopMate — AI Laptop Recommendation System

LaptopMate adalah aplikasi rekomendasi laptop berbasis AI ringan untuk membantu pengguna menemukan pilihan laptop terbaik sesuai kebutuhan dan anggaran.

Aplikasi ini menggunakan dataset `laptop_price_dataset.csv` dan model TF-IDF untuk menghitung kesamaan antara jenis penggunaan (Gaming, Editing, Coding, Office, AI Training) dengan spesifikasi laptop.

## Fitur

- Rekomendasi laptop berdasarkan kategori penggunaan
- Filter budget pengguna
- API Flask sederhana dengan endpoint rekomendasi, statistik, dan slideshow
- UI frontend statis di `laptopku.html`

## Struktur Proyek

- `app.py` — backend Flask
- `laptopku.html` — frontend HTML / UI
- `laptop_price_dataset.csv` — dataset laptop
- `model/` — artefak model TF-IDF dan data terproses
- `notebook.ipynb` — notebook eksplorasi dan pelatihan model

## Instalasi

1. Buat virtual environment (opsional):

```bash
python -m venv .venv
```

2. Aktifkan virtual environment:

```powershell
.\.venv\Scripts\Activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
python app.py
```

Kemudian buka `http://localhost:5000` di browser.

## API Endpoint Utama

- `POST /recommend` — kirim JSON `{ "usage": "Gaming", "budget": 1500, "top_n": 6 }`
- `GET /stats` — statistik dataset
- `GET /slideshow/<category>` — top laptop per kategori
- `GET /categories` — daftar kategori

## Judul Repository

**LaptopMate — AI Laptop Recommendation System**

> Nama ini mencerminkan aplikasi rekomendasi laptop bertenaga AI yang mudah digunakan dan cocok untuk berbagai kebutuhan.
