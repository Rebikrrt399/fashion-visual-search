# 🛍️ Fashion E-Commerce AI System

A computer vision pipeline for fashion product intelligence — built with CLIP embeddings, FAISS vector search, and DBSCAN clustering.

---

## 🔍 What It Does

| Feature | Description |
|---|---|
| **Reverse Product Search** | Search fashion images using plain text (e.g. "blue casual shirt") |
| **Duplicate Detection** | Automatically groups near-identical products using DBSCAN clustering |
| **Recommendation Engine** | Finds visually similar products using embedding-based nearest neighbour search |
| **Embedding Visualisation** | t-SNE plot of CLIP embeddings coloured by cluster |

---

## 🧠 How It Works

All three tasks share the same core pipeline:

```
Fashion Images (5000)
        ↓
CLIP ViT-B/32 (sentence-transformers)
        ↓
512-dim embeddings (L2 normalised)
        ↓
FAISS IndexFlatIP (cosine similarity)
        ↓
Search / Cluster / Recommend
```

- **CLIP** encodes both images and text into the same vector space, enabling cross-modal search
- **FAISS** provides millisecond-speed nearest neighbour lookup at scale
- **DBSCAN** clusters products by visual similarity without needing to specify the number of clusters upfront

---

## 🗂️ Project Structure

```
├── notebook.ipynb        # Main notebook with all tasks
├── image_embeddings.npy  # Saved CLIP embeddings (generated on first run)
├── faiss_index.bin       # Saved FAISS index (generated on first run)
└── README.md
```

---

## ⚙️ Setup

```bash
pip install sentence-transformers faiss-cpu scikit-learn tqdm matplotlib pillow
```

Dataset: [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) from Kaggle

---

## 🚀 Usage

**Text-to-Image Search**
```python
scores, indices = search_product("blue casual shirt", k=5)
```

**Embedding-Based Recommendations**
```python
similar_indices = recommend(query_idx=0, k=5)
```

**Duplicate Detection**
```python
# DBSCAN groups visually identical products
labels = DBSCAN(eps=0.08, min_samples=1, metric="cosine").fit_predict(embeddings)
```

---

## 🛠️ Tech Stack

- `sentence-transformers` — CLIP ViT-B/32 image & text encoding
- `faiss-cpu` — vector similarity search
- `scikit-learn` — DBSCAN clustering, t-SNE visualisation
- `Pillow` — image loading and preprocessing
- `NumPy / Pandas / Matplotlib` — data handling and visualisation

---

## 📌 Key Design Decisions

- **Memory-safe batch encoding** — images are loaded and encoded in batches of 64 to avoid RAM overflow
- **L2 normalisation before indexing** — ensures `IndexFlatIP` gives true cosine similarity
- **Crash-resilient indexing** — embeddings and FAISS index are saved to disk after first run and reloaded on subsequent runs, skipping re-encoding
- **eps sensitivity check** — DBSCAN threshold validated across multiple values before finalising

---

## 📄 License

MIT
