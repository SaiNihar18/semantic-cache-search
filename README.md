# Semantic Cache Search Engine
### Fast, Cluster-Aware Document Retrieval with Intelligent Caching

<p align="left">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI"/>
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker"/>
  <img src="https://img.shields.io/badge/FAISS-00ADD8?style=flat-square" alt="FAISS"/>
  <img src="https://img.shields.io/badge/SentenceTransformers-FF6F00?style=flat-square" alt="Transformers"/>
</p>

**Live Demo:** [https://semantic-cache-search.onrender.com/docs](https://semantic-cache-search.onrender.com/docs)

A semantic search API and website that intelligently retrieves documents from the 20 Newsgroups dataset. Instead of relying on keyword matching, this system understands meaning through transformer embeddings, groups documents into fuzzy clusters, and maintains a smart cache that recognizes when users ask the same question in different ways.

---

## 🔍 Project Overview

Traditional keyword search fails when queries use different words to express the same idea. This system solves that problem by:

- **Understanding context**: Converts text into 384-dimensional semantic vectors that capture meaning, not just words
- **Smart clustering**: Groups similar documents using probabilistic models (GMM), allowing documents to belong to multiple topics
- **Intelligent caching**: Remembers previous queries and answers repeated and some reworded queries from memory
- **Fast retrieval**: Uses FAISS for millisecond vector similarity searches across about 20,000 documents

**Example:** Both *"How do rockets work?"* and *"How does a rocket work?"* retrieve the same cached result because their similarity (about 0.93) is above the 0.85 threshold.

---

## 🏗️ System Architecture

The system follows a multi-stage pipeline designed for both accuracy and speed:
```mermaid
flowchart TD
    A[User Query] --> B[SentenceTransformer Encoder]
    B --> C[384-D Vector Embedding]
    A -->|Same text as before| F
    C --> D[PCA + GMM Cluster Predictor]
    D --> E{Check Semantic Cache}

    E -->|Similarity ≥ 0.85| F[✓ Cache HIT]
    E -->|Similarity < 0.85| G[✗ Cache MISS]

    F --> H[Return Cached Result]
    G --> I[FAISS Vector Search]
    I --> J[Retrieve Document]
    J --> K[Update Cache]
    K --> L[Return Fresh Result]

    style F fill:#d4edda,stroke:#28a745,color:#000
    style G fill:#f8d7da,stroke:#dc3545,color:#000
    style H fill:#d1ecf1,stroke:#0c5460,color:#000
    style L fill:#d1ecf1,stroke:#0c5460,color:#000
```

### How It Works

| Stage | Component | Purpose |
|-------|-----------|---------|
| **1. Encoding** | SentenceTransformer (`all-MiniLM-L6-v2`) | Converts query text into a 384-dimensional vector that captures semantic meaning |
| **2. Clustering** | Gaussian Mixture Model (GMM) | Predicts which topic cluster(s) the query belongs to (soft assignment) |
| **3. Cache Lookup** | Semantic Cache | Searches only within the predicted cluster for similar past queries |
| **4. Vector Search** | FAISS | If cache misses, compares the query with every piece of every document |
| **5. Storage** | Cache Update | Stores the new query-result pair in the appropriate cluster bucket |

---

## 🗃️ Dataset

**20 Newsgroups Dataset**  
A collection of approximately 20,000 newsgroup documents spanning 20 different topics:

| Category Examples | Document Count |
|-------------------|----------------|
| `comp.graphics`, `comp.sys.ibm.pc.hardware` | Technology & Computing |
| `rec.autos`, `rec.sport.baseball` | Recreation & Sports |
| `sci.space`, `sci.med` | Science |
| `talk.politics.guns`, `talk.religion.misc` | Discussions |

Each post is prepared twice:

- **Readable text** for display: original capitals, numbers, punctuation, paragraphs and quotes. Email addresses and encoded files are removed.
- **Search text** for embeddings: the subject plus the author's own words, without quoted lines, "someone writes" lines, short signatures or email addresses.

Copies of a post sent to several groups are merged, and posts under 10 words are not indexed. The text and its details are stored in a SQLite file, `data/app/docs.db`.

**Long posts:** the embedding model reads at most 256 tokens, so posts are split into overlapping pieces (35,824 pieces from 19,190 posts), each starting with the subject. A search matches pieces, then returns each post once, with its best piece as the snippet.

| Test (`eval/`) | Before | With pieces |
|---|---|---|
| Post found in the top 5 from a sentence deep inside it (300 queries) | 20% | 70% |
| Top 5 results from the expected topic (100 queries) | 88% | 90% |

---

## ⚙️ Key Components

### 1. **Embedding Model** (`src/embedding_model.py`)
- Uses `sentence-transformers/all-MiniLM-L6-v2` for lightweight, fast inference
- Produces 384-dimensional dense vectors
- The server runs it with ONNX Runtime (no PyTorch); the index is built with sentence-transformers, and a test checks the two agree
- L2-normalized for accurate cosine similarity via inner product

**Why this model?**  
MiniLM balances speed and quality. Unlike larger models like BERT-large (350M+ parameters), MiniLM (22M parameters) runs efficiently on CPU while maintaining excellent semantic understanding.

### 2. **Vector Store** (`src/vector_store.py`)
- FAISS inner product search over every piece, stored with 8-bit compression (4x smaller, same results on the tests)
- Returns the top 1 to 20 posts (default 5), each once, in milliseconds

**Why FAISS?**  
Local in-memory search eliminates network latency. For a 20K document corpus, FAISS searches every vector without the complexity of managed vector databases like Pinecone or Weaviate.

### 3. **Fuzzy Clustering** (`src/clustering.py`)
- Each post's piece vectors are averaged, reduced from 384 to 20 dimensions with PCA, and grouped by a Gaussian Mixture Model (full covariance, 20 clusters)
- BIC has its lowest point at 20 clusters ([chart](eval/results/bic.png)), in 5 of 5 random starts
- About 12% of posts have a second cluster with probability 0.20 or more; most still belong mainly to one
- Each cluster is named by its distinctive words, for example "space, nasa, launch" ([clusters against topic folders](eval/results/clusters_by_topic.png))
- Stored as plain arrays in `data/app/gmm_params.npz`

**What the clusters are used for:** organising the cache, showing the topic mix of a query and naming each result's group. Document search is **not** limited by cluster: searching only a query's top cluster would have lost 13% of the results full search finds (4% with three clusters).

**Why GMM over K-Means?**  
Documents often span multiple topics. GMM assigns soft probabilities rather than hard boundaries, better capturing the fuzzy nature of real-world text.

### 4. **Semantic Cache** (`src/semantic_cache.py`)
The cache answers in two steps:

1. **Same text** (ignoring case, extra spaces and end punctuation): answered at once, without running the model.
2. **Same meaning:** the query is embedded and compared with saved queries in its three most likely clusters. A similarity of 0.85 or more is a hit.

It keeps at most 2,000 entries, drops the least recently used first, only reuses an answer for the same `top_k` and `category`, and is safe with simultaneous requests. It lives in memory, so it is empty after a restart (and the free host restarts after being idle).

**Cache Structure:**
```python
entries    = {(query_text, top_k, category): {"embedding": ..., "results": [...], "cluster": 3}, ...}  # oldest use first
by_cluster = {3: {key, key, ...}, 12: {...}}
```

Checking three clusters finds as much as comparing with every saved query on the test pairs (29 of 100 reworded questions at 0.85); checking one cluster finds 24.

---

## 💡 Semantic Cache Design

### The Problem
Traditional caches use exact string matching:
```python
cache["what is python"] != cache["explain python language"]
```
Both queries mean the same thing, but a standard cache treats them as different.

### Our Solution
Compare the **semantic similarity** of query embeddings:
```python
similarity = cosine(embed("How do rockets work?"), embed("How does a rocket work?"))
# similarity = 0.93 → Cache HIT!
```

### Measured Behaviour

Measured on 76 pairs of reworded questions and 76 pairs of related but different questions (`eval/cache_pairs.json`, hand-written, so treat as indicative):

| Threshold | Reworded questions that hit | Different questions that wrongly hit |
|-----------|-----------------------------|--------------------------------------|
| 0.70 | 68% | 18% |
| 0.80 | 46% | 10% |
| **0.85** (default) | **29%** | **5%** |
| 0.90 | 12% | 3% |

0.85 is the default because it is the lowest value that keeps wrong matches at about 5 in 100 ([chart](eval/results/cache_threshold.png)).

**Time inside the server** (`python eval/speed_report.py`, one laptop, network not included):

| Kind of answer | Typical time |
|---|---|
| New question (search) | 12 ms |
| Reworded question found by meaning | 9 ms |
| Same text again | under 1 ms |

A hit by meaning saves little, because most of the time goes into running the model, which it still has to do.

Run `python eval/run_eval.py --name <label>` to measure search, cache, clustering and speed. Results are saved in `eval/results/`.

---

## 📦 Installation

### Prerequisites
- Python 3.12 (the version used in Docker)
- Node.js 22 for the website

### Local Setup
```bash
git clone https://github.com/SaiNihar18/semantic-cache-search.git
cd semantic-cache-search

python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate        # macOS/Linux

pip install -r requirements.txt
python -m pipeline.download_model   # about 90 MB, once, into models/
uvicorn api.main:app --port 8000
```

The API is then at [http://localhost:8000/docs](http://localhost:8000/docs). In a second terminal, start the website:

```bash
cd frontend
npm install
npm run dev
```

### Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `ADMIN_TOKEN` | not set | Password for clearing the cache. Without it, clearing is disabled |
| `RATE_LIMIT_PER_MINUTE` | 30 | Searches per visitor per minute (0 = no limit) |
| `RATE_LIMIT_TOTAL_PER_MINUTE` | 600 | Searches from everyone per minute (0 = no limit) |
| `ALLOWED_ORIGINS` | not set | Extra website addresses allowed to call the API |

### Docker
```bash
docker build -t semantic-cache .
docker run -p 8000:8000 -e ADMIN_TOKEN=choose-a-password semantic-cache
```

The image contains the data files and the model, and installs only what the server needs.

### Rebuilding the data, testing and measuring
```bash
pip install -r requirements-dev.txt
tar -xzf data/20_newsgroups.tar.gz -C data/raw
python -m pipeline.build          # several minutes on a CPU
python -m pytest tests
python eval/run_eval.py --name my-run
python eval/speed_report.py
```

The server refuses to start if the files in `data/app/` do not match each other. The notebooks show the original exploration; the running app uses only what `pipeline/` builds. GitHub Actions runs the tests, the website build and a Docker start-up check on every push.

**Memory:** the loaded server used about 204 MB on a Windows laptop (429 MB with PyTorch).

---

## 🔌 API Endpoints

### `POST /query` — Semantic Search

Performs a semantic search with intelligent caching.

**Request:**
```json
{
  "query": "How do neural networks learn?",
  "top_k": 5
}
```

`top_k` (1 to 20, default 5), `category` (one of the 20 topic folders) and `similarity_threshold` (0.70 to 0.98) are optional. A cached answer is only reused for the same `top_k` and `category`.

Send `use_cache: false` to search afresh and replace the saved answer; add `rejected_match` to report that a cached answer did not fit (it is logged).

The response also has `query_clusters` (the query's top three clusters), `exact_match` and `timings_ms`.

**Response:**
```json
{
  "query": "How do neural networks learn?",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": null,
  "result": "best matching piece of the top document...",
  "results": [
    {"doc_id": 123, "category": "sci.electronics", "text": "...", "similarity_score": 0.51, "dominant_cluster": 12}
  ],
  "dominant_cluster": 12
}
```

**Response Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `query` | string | The original user query |
| `cache_hit` | boolean | Whether result came from cache |
| `matched_query` | string | The cached query that matched (if cache hit) |
| `similarity_score` | float | Cosine similarity to matched query (0.0–1.0) |
| `result` | string | The best matching piece of the top document |
| `results` | array | Up to `top_k` documents, each with `subject`, `categories` and its best matching piece |
| `dominant_cluster` | integer | Predicted topic cluster (0–19) |

---

### `GET /cache/stats` — Cache Metrics

Returns real-time cache performance statistics.

**Response:**
```json
{
  "total_entries": 47,
  "hit_count": 18,
  "miss_count": 29,
  "hit_rate": 0.383,
  "exact_hit_count": 11,
  "reported_wrong_hits": 1,
  "server_ms": {"hit": {"p50": 0.02, "p95": 9.8}, "miss": {"p50": 12.1, "p95": 15.0}}
}
```
(Example values.)

---

### `DELETE /cache` — Clear Cache

Flushes all cached entries and resets statistics. Needs the `X-Admin-Token` header to match the server's `ADMIN_TOKEN`.

**Response:**
```json
{
  "message": "cache cleared"
}
```

---

### `GET /document/{doc_id}` — One Document

Returns the full readable article with its subject, groups and cluster probabilities.

### `GET /clusters` — Cluster Names

Returns each cluster's distinctive words, main topic folders and size.

### `GET /health` — Status

Returns the model name, document count and cluster count.

---

## 📝 Example API Usage

### Using cURL
```bash
# First query (cache miss)
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is atheism?"}'

# Similar query (cache hit)
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "Explain atheism beliefs"}'

# Check cache statistics
curl "http://localhost:8000/cache/stats"

# Clear the cache
curl -X DELETE "http://localhost:8000/cache" -H "X-Admin-Token: $ADMIN_TOKEN"
```

### Using Python
```python
import requests

# Search query
response = requests.post(
    "http://localhost:8000/query",
    json={"query": "How does encryption work?"}
)
result = response.json()

print(f"Cache Hit: {result['cache_hit']}")
print(f"Cluster: {result['dominant_cluster']}")
print(f"Result: {result['result'][:200]}...")

# Get statistics
stats = requests.get("http://localhost:8000/cache/stats").json()
print(f"Hit Rate: {stats['hit_rate']:.1%}")
```

### Using JavaScript (fetch)
```javascript
// Search query
const response = await fetch('http://localhost:8000/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ query: 'What is quantum computing?' })
});

const data = await response.json();
console.log(`Cache Hit: ${data.cache_hit}`);
console.log(`Result: ${data.result}`);
```

---

## 🗂️ Project Structure
```
Semantic_Cache/
├── api/main.py              # FastAPI application and routes
├── src/                     # Cache, model, vector store, GMM, limits, settings, data checks
├── pipeline/                # Rebuilds the data; downloads the model
├── eval/                    # Test questions, measurement scripts, results and charts
├── tests/                   # Automated tests
├── notebooks/               # Original exploration (not used by the app)
├── frontend/                # React website
├── data/
│   ├── 20_newsgroups.tar.gz # The original dataset
│   └── app/                 # What the API loads: index, SQLite file, GMM, manifest
├── Dockerfile
└── requirements*.txt        # Server, data building, and development libraries
```

---

## 🔩 Technologies Used

| Category | Technology | Purpose |
|----------|-----------|---------|
| **API** | FastAPI + Uvicorn | Web API with automatic documentation |
| **Embeddings** | all-MiniLM-L6-v2 (ONNX Runtime; sentence-transformers to build) | Turns text into vectors |
| **Vector Search** | FAISS | Searches every piece, with 8-bit compression |
| **Storage** | SQLite | Article and piece text |
| **Clustering** | PCA + Gaussian Mixture Model | Soft topic clusters |
| **Website** | React, TanStack Start, Tailwind CSS | Search interface |
| **Hosting** | Render (API), Vercel (website) | Free plans |

---

## 🔭 Future Enhancements

- **Hybrid retrieval** combining semantic vectors with keyword search
- **Better cache matching**, since only about 3 in 10 reworded questions are recognised
- **Approximate search** (FAISS IVF or HNSW) if the corpus grows a lot
- **A cache that survives restarts**

---

## 📋 License

This project was built as part of the **Trademarkia AI/ML Engineer Assessment**.

---

## 🧑‍💻 Author

**Sai Nihar**  
GitHub: [@SaiNihar18](https://github.com/SaiNihar18)
