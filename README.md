# 🎬 Movie Recommender — Collaborative + Content Filtering (Mini Project)

A clean, starter-friendly repo that implements **both** collaborative filtering (user–item interactions) and **content-based filtering** (movie metadata text), then **hybrid-combines** them for better recommendations.

> Designed as a compact, interview-ready portfolio project. Works out-of-the-box with **MovieLens 100K**.

---

## 🎯 AIM

The aim of this project is to build a **Movie Recommendation System** that provides personalized suggestions to users. The system should be able to recommend movies even when user history is sparse (cold-start problem) and balance accuracy with interpretability.

---

## 🛠️ How We Are Solving It

1. **Collaborative Filtering (CF)**
   - Learns from user–item rating interactions.  
   - Uses **cosine similarity** and **TruncatedSVD** (matrix factorization) to capture hidden preferences.

2. **Content-Based Filtering (CB)**
   - Uses movie metadata (`title`, `genres`) to create a **TF–IDF vector space model**.  
   - Finds similar movies via **cosine similarity** even if ratings are missing.

3. **Hybrid Approach**
   - Combines CF and CB scores into a single recommendation list.  
   - Allows tuning with `alpha` to balance collaborative vs content-based influence.  
   - Handles **cold-start users** gracefully with CB fallback.

4. **API Service**
   - Built with **FastAPI**, exposing endpoints for **user recommendations** and **item-to-item recommendations**.

---

## 🚀 Quickstart

```bash
# 1) Create & activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Download & prepare MovieLens 100K
python scripts/prepare_data.py

# 4) Build content index (TF-IDF)
python scripts/build_content_index.py

# 5) Train collaborative models (cosine & SVD)
python scripts/train_collab.py

# 6) Get top-N recommendations for a user
python scripts/recommend.py --user_id 42 --top_k 10 --alpha 0.6

# 7) Run the API
uvicorn src.api.app:app --reload --port 8000
```

---

## 📦 Data

- Default = **MovieLens 100K** (ml-100k) from GroupLens.  
- `scripts/prepare_data.py` downloads & normalizes the CSVs into `data/processed/`.  

> You can switch to MovieLens 1M by changing the config in `src/config.py`.

---

## 🚀 Script Usage

### 1. Download & Prepare MovieLens Data
```bash
python scripts/prepare_data.py
```

### 2. Build Content Index (TF–IDF)
```bash
python scripts/build_content_index.py
```

### 3. Train Collaborative Filtering
```bash
python scripts/train_collab.py
```

### 4. Get Top-N Recommendations for a User
```bash
python scripts/recommend.py --user_id 42 --top_k 10 --alpha 0.6
```

---

## 🌐 API Endpoints

### Health Check
```
GET /health
```
Response:
```json
{ "status": "ok" }
```

### User Recommendations
```
GET /recommend/user/{user_id}?top_k=10&alpha=0.6
```
Response:
```json
{
  "user_id": 42,
  "top_k": 10,
  "alpha": 0.6,
  "items": [
    { "movie_id": 50, "title": "Star Wars (1977)", "score": 1.23 },
    { "movie_id": 172, "title": "Empire Strikes Back, The (1980)", "score": 1.18 }
  ]
}
```

### Item-to-Item Recommendations
```
GET /recommend/item/{movie_id}?top_k=10
```
Response:
```json
{
  "movie_id": 50,
  "top_k": 10,
  "items": [
    { "movie_id": 172, "title": "Empire Strikes Back, The (1980)", "score": 0.87 },
    { "movie_id": 181, "title": "Return of the Jedi (1983)", "score": 0.81 }
  ]
}
```

---

## 📊 Evaluation

- `src/evaluation.py` exposes:  
  - **RMSE/MAE** for rating prediction (CF/SVD)  
  - **Recall@K / MAP@K** for top-N recommenders  
- Example usage integrated in `scripts/train_collab.py`  

---

## 🔧 Tweakables

- `src/config.py`  
  - `DATASET` = `ml-100k` or `ml-1m`  
  - `MIN_RATINGS_PER_USER`, `MIN_RATINGS_PER_ITEM`  
  - `SVD_COMPONENTS`, `TOP_K_SIMILARITY`  
  - `CB_FIELDS` — which text fields to use  

- `scripts/recommend.py`  
  - `--alpha` to blend CF vs CB  

---

## 🛣️ Roadmap (Future Enhancements)

- Popularity + recency priors  
- Implicit feedback (watch/like) support  
- Model persistence (`joblib`) & offline artifacts  
- Dockerfile & CI tests  
- Streamlit demo UI  

---

## ✅ License

MIT — use freely for learning and demos.
