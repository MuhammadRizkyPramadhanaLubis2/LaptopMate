"""
app.py — Flask Backend untuk Sistem Rekomendasi LaptopMate
=========================================================
Endpoint:
  GET  /                  → serve laptopku.html
  POST /recommend         → JSON rekomendasi dari model TF-IDF
  GET  /stats             → statistik dataset untuk EDA di frontend
  GET  /slideshow/<cat>   → top laptops per kategori (slideshow)

Jalankan:
  pip install flask scikit-learn joblib pandas
  python app.py
"""

import os, re, json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

app = Flask(__name__, static_folder=".", template_folder=".")

# ─────────────────────────────────────────────────────────
# LOAD MODEL & DATA
# ─────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(BASE_DIR, "model")
DATA_PATH  = os.path.join(BASE_DIR, "laptop_price_dataset.csv")

print("⏳ Loading dataset dan model...")

# Load raw dataset
df_raw = pd.read_csv(DATA_PATH)

# Load model artifacts (jika sudah ada dari notebook)
_model_ready = False
tfidf        = None
tfidf_matrix = None
df           = None

if all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in
       ["tfidf_vectorizer.pkl", "tfidf_matrix.pkl", "processed_df.csv"]):
    try:
        tfidf        = joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
        tfidf_matrix = joblib.load(os.path.join(MODEL_DIR, "tfidf_matrix.pkl"))
        df           = pd.read_csv(os.path.join(MODEL_DIR, "processed_df.csv"))
        _model_ready = True
        print(f"✅ Model loaded — {df.shape[0]} laptops, {tfidf_matrix.shape[1]} features")
    except Exception as e:
        print(f"⚠️  Model load error: {e} — rebuilding...")

# Jika model belum ada, build on-the-fly
if not _model_ready:
    print("🔨 Building model on-the-fly (jalankan notebook dulu untuk training proper)...")

    df = df_raw.copy()

    def gpu_tier(gpu):
        g = str(gpu).lower()
        if any(k in g for k in ["1080","1070","quadro","rx 580","vega"]): return 4
        if any(k in g for k in ["1060","1050 ti","rx 570","radeon pro"]):  return 3
        if any(k in g for k in ["1050","940","mx","radeon r9","rx 4"]):    return 2
        return 1

    def extract_storage_gb(mem):
        total = 0
        for match in re.findall(r"(\d+)(GB|TB)", mem, re.IGNORECASE):
            total += int(match[0]) * (1024 if match[1].upper() == "TB" else 1)
        return total

    df["gpu_tier"]   = df["GPU_Type"].apply(gpu_tier)
    df["storage_gb"] = df["Memory"].apply(extract_storage_gb)
    df["has_ssd"]    = df["Memory"].str.lower().str.contains("ssd").astype(int)
    df["has_hdd"]    = df["Memory"].str.lower().str.contains("hdd").astype(int)

    def build_feature_text(row):
        ssd_tag   = "SSD FastStorage" if row["has_ssd"] else ""
        hdd_tag   = "HDD Storage"     if row["has_hdd"] else ""
        gpu_tags  = {4:"HighEndGPU DedicatedGPU", 3:"MidRangeGPU DedicatedGPU",
                     2:"EntryGPU DedicatedGPU",   1:"IntegratedGPU"}.get(row["gpu_tier"], "")
        ram_tag   = "HighRAM" if row["RAM (GB)"] >= 16 else ("MidRAM" if row["RAM (GB)"] >= 8 else "LowRAM")
        price_tag = "Premium" if row["Price (Euro)"] > 1500 else ("MidRange" if row["Price (Euro)"] > 700 else "Budget")
        return " ".join(filter(None, [
            row["Company"], row["TypeName"], row["CPU_Company"],
            row["CPU_Type"], row["GPU_Company"], row["GPU_Type"],
            row["OpSys"], ssd_tag, hdd_tag, gpu_tags, ram_tag, price_tag,
            f"RAM{row['RAM (GB)']}GB", row["TypeName"]
        ]))

    df["feature_text"] = df.apply(build_feature_text, axis=1)

    tfidf        = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    tfidf_matrix = tfidf.fit_transform(df["feature_text"])

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(tfidf,        os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))
    joblib.dump(tfidf_matrix, os.path.join(MODEL_DIR, "tfidf_matrix.pkl"))
    df.drop(columns=["feature_text"]).to_csv(os.path.join(MODEL_DIR, "processed_df.csv"), index=False)
    print("✅ Model built & saved.")

# ─────────────────────────────────────────────────────────
# CATEGORY QUERY VECTORS
# ─────────────────────────────────────────────────────────
CATEGORY_QUERIES = {
    "Gaming":      "Gaming DedicatedGPU HighEndGPU Nvidia GTX SSD HighRAM RAM16GB RAM8GB",
    "Editing":     "Editing DedicatedGPU MidRangeGPU SSD HighRAM RAM16GB Workstation",
    "Coding":      "Coding Programming SSD MidRAM RAM8GB HighRAM Ultrabook Notebook",
    "Office":      "Office Budget Notebook MidRange Windows SSD RAM4GB RAM8GB",
    "AI Training": "AI Training HighEndGPU DedicatedGPU Nvidia HighRAM RAM16GB Premium SSD",
}

TAGLINES = {
    "Gaming":      ["Dominasi setiap frame.", "No lag, no mercy.", "Power untuk para pejuang game.",
                    "Built for the battlefield.", "Raja arena gaming.", "Performa ekstrem, sensasi nyata."],
    "Editing":     ["Kreasi tanpa batas.", "Warna, detail, dan kecepatan.", "Ekspresikan visimu.",
                    "Render lebih cepat, kerja lebih smart.", "Untuk para kreator sejati.", "Visual storytelling dimulai di sini."],
    "Coding":      ["Compile tanpa hambatan.", "Debug dengan kecepatan cahaya.", "Stack siap, kode mengalir.",
                    "Build anything, anywhere.", "Untuk arsitek kode digital.", "Multitasking jadi mainan."],
    "Office":      ["Produktif setiap hari.", "Ringan, cepat, andal.", "Kerja cerdas, hasil maksimal.",
                    "Teman setia di setiap tugas.", "Efisiensi di genggamanmu.", "Profesional, elegan, terjangkau."],
    "AI Training": ["Train faster, think bigger.", "GPU-powered intelligence.", "Data besar, performa besar.",
                    "Masa depan AI dimulai di sini.", "Unlock deep learning potential.", "Model kuat butuh mesin kuat."],
}

# ─────────────────────────────────────────────────────────
# HELPER
# ─────────────────────────────────────────────────────────
def row_to_dict(row, idx, usage):
    taglines = TAGLINES.get(usage, TAGLINES["Office"])
    return {
        "company":    row["Company"],
        "product":    row["Product"],
        "type":       row["TypeName"],
        "gpu":        row["GPU_Type"],
        "ram":        int(row["RAM (GB)"]),
        "memory":     row["Memory"],
        "cpu":        row["CPU_Type"],
        "freq":       float(row["CPU_Frequency (GHz)"]),
        "screen":     float(row["Inches"]),
        "res":        row["ScreenResolution"],
        "weight":     float(row["Weight (kg)"]),
        "os":         row["OpSys"],
        "price":      round(float(row["Price (Euro)"]), 2),
        "similarity": round(float(row.get("similarity_score", 0)), 4),
        "tagline":    taglines[idx % len(taglines)],
    }

# ─────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "laptopku.html")

@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Body JSON:
      { "usage": "Gaming", "budget": 1500, "top_n": 6 }
    Returns:
      { "results": [...], "count": N, "usage": "...", "budget": ... }
    """
    data    = request.get_json(force=True)
    usage   = data.get("usage", "Office")
    budget  = float(data.get("budget", 1500))
    top_n   = int(data.get("top_n", 6))

    # Filter budget
    mask        = df["Price (Euro)"] <= budget
    df_filtered = df[mask].copy()

    if df_filtered.empty:
        return jsonify({"results": [], "count": 0, "usage": usage, "budget": budget,
                        "message": "Budget terlalu kecil. Tidak ada laptop ditemukan."})

    filtered_idx    = df_filtered.index.tolist()
    filtered_matrix = tfidf_matrix[filtered_idx]

    # TF-IDF cosine similarity
    query       = CATEGORY_QUERIES.get(usage, usage)
    query_vec   = tfidf.transform([query])
    cos_scores  = cosine_similarity(query_vec, filtered_matrix).flatten()

    df_filtered = df_filtered.copy()
    df_filtered["similarity_score"] = cos_scores
    df_filtered = df_filtered.sort_values("similarity_score", ascending=False).head(top_n)

    results = [row_to_dict(row, i, usage) for i, (_, row) in enumerate(df_filtered.iterrows())]

    return jsonify({
        "results": results,
        "count":   len(results),
        "usage":   usage,
        "budget":  budget,
    })


@app.route("/slideshow/<category>")
def slideshow(category):
    """Top 6 laptops per category untuk slideshow (tanpa filter budget)."""
    query       = CATEGORY_QUERIES.get(category, category)
    query_vec   = tfidf.transform([query])
    cos_scores  = cosine_similarity(query_vec, tfidf_matrix).flatten()

    df_slide = df.copy()
    df_slide["similarity_score"] = cos_scores
    df_slide = df_slide.sort_values("similarity_score", ascending=False).head(6)

    results = [row_to_dict(row, i, category) for i, (_, row) in enumerate(df_slide.iterrows())]
    return jsonify({"category": category, "results": results})


@app.route("/stats")
def stats():
    """Statistik dataset untuk ditampilkan di frontend."""
    brand_dist  = df_raw["Company"].value_counts().head(10).to_dict()
    type_dist   = df_raw["TypeName"].value_counts().to_dict()
    gpu_dist    = df_raw["GPU_Company"].value_counts().to_dict()
    ram_dist    = df_raw["RAM (GB)"].value_counts().sort_index().to_dict()
    price_stats = df_raw["Price (Euro)"].describe().round(2).to_dict()

    return jsonify({
        "total":       len(df_raw),
        "brand_dist":  brand_dist,
        "type_dist":   type_dist,
        "gpu_dist":    gpu_dist,
        "ram_dist":    {str(k): v for k, v in ram_dist.items()},
        "price_stats": price_stats,
    })


@app.route("/categories")
def categories():
    return jsonify({"categories": list(CATEGORY_QUERIES.keys())})


# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("LaptopMate Flask API running at http://localhost:5000")
    print("   Endpoint: POST /recommend  |  GET /slideshow/<cat>  |  GET /stats")
    app.run(debug=True, port=5000)
