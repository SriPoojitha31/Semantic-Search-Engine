# Semantic Search Engine with Fuzzy Clustering and Semantic Cache

This project implements a lightweight semantic search service over the
20 Newsgroups dataset.  The architecture is modular and designed to be
readable, maintainable, and easy to extend.

## 🏗️ System Architecture

The project is organized to separate concerns clearly.  A central
semantic search pipeline coordinates embedding, vector storage, fuzzy
clustering, and caching.  The FastAPI layer simply wraps this pipeline,
keeping business logic out of the web service.

```
               +-------------------------+
               |    FastAPI / API Layer  |
               +-------------------------+
                           |
                           v
               +-------------------------+
               | SemanticSearchPipeline  |
               | - embedder              |
               | - vector_store          |
               | - cluster_model         |
               | - semantic_cache        |
               +-------------------------+
                           |
     +-----------+---------+----------+-----------+
     |           |                    |           |
     v           v                    v           v
+--------+   +--------+   +--------------------+ +--------+
| Embeds |   | FAISS  |   | GaussianMixture    | | Cache  |
| model  |   | index  |   | (Fuzzy clustering) | | router |
+--------+   +--------+   +--------------------+ +--------+

```

At startup the server loads the dataset, computes embeddings for every
document, constructs a FAISS index, trains a fuzzy clustering model, and
initializes the cache.  Queries hit the pipeline which determines the
cluster, checks the cache, and falls back to FAISS search.

---

## 📌 Embedding Model Choice

We use the `all-MiniLM-L6-v2` model from [sentence-transformers](https://www.sbert.net/).
It produces 384‑dimensional vectors rapidly and with good semantic
quality.  The model is small, enabling fast startup and low memory usage—
important for an assignment-scale service.  Its compact size also keeps
GPU/CPU requirements minimal.

---

## 🎯 Fuzzy Clustering Strategy

Rather than hard assignments (e.g. KMeans), we train a Gaussian Mixture
Model (GMM) on the document embeddings.  GMM outputs a probability vector
for each document, reflecting the idea that a piece of text may belong to
multiple topics.  The service uses the highest-probability component as
the "dominant" cluster for reporting and caching.  The probabilistic
output also enables boundary document analysis and visualization.

---

## 📊 Cluster Visualization

The `analysis/cluster_visualization.py` module uses UMAP to reduce
embeddings to 2D and plots them with matplotlib.  Colors indicate the
dominant cluster.  Running `python run_analysis.py` will generate
`cluster_visualization.png`, which helps explain the structure and
overlaps in the 20 Newsgroups dataset.

When applied to the full 20 Newsgroups corpus the projection typically
reveals tight groups corresponding to categories such as `sci.space`,
`comp.graphics`, `rec.autos`, and `talk.politics.misc`.  Some clusters
blend into each other—for example, `sci.space` and `sci.crypt` or
`comp.graphics` and `comp.os.ms-windows.misc`—reflecting shared
vocabulary about computing or scientific topics.  These overlapping areas
are precisely where fuzzy clustering shines, as documents in these zones
receive comparable probabilities for multiple clusters.

---

## 💾 Semantic Cache Design

A custom in-memory cache stores objects containing:

* original query text
* query embedding
* the search result (the top document returned by FAISS)
* the cluster ID assigned to the query

When a new query arrives we compute cosine similarity with every cached
embedding.  If the highest similarity exceeds a threshold (default
0.85) the cache returns a hit.  Otherwise, the query is forwarded to the
vector store and the result is cached.

### 🔄 Cluster-Aware Cache Optimization

To improve lookup efficiency as the cache grows, entries are now grouped
by their associated cluster.  During lookup only the bucket corresponding
to the query's dominant cluster is searched, reducing complexity and
ensuring the cache scales to larger workloads.  This modification is
implemented in `cache/semantic_cache.py` and is transparent to the API.

### ⚖️ Threshold Trade-offs

* **Higher threshold (e.g. 0.9+)**: fewer false hits, but more misses and
  less reuse of results.
* **Lower threshold (e.g. 0.7)**: more aggressive reuse but risk of
  returning stale / loosely-related results.

---

## 🔍 Boundary Document Analysis

Some documents sit between topics and receive similar probabilities for
multiple clusters.  The `analysis/boundary_analysis.py` module identifies
these "boundary" documents by looking at the gap between the top two
cluster probabilities.  The top 20 ambiguous documents can be printed for
inspection, aiding explainability and dataset cleaning.

---

## 🚀 How to Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Ensure the `twenty_newsgroups` folder is in project root.

uvicorn api.main:app --reload
```

To generate cluster visualizations:

```bash
python run_analysis.py
```

To examine boundary documents:

```bash
python analysis/boundary_analysis.py
```

### 📦 Docker Deployment

A `Dockerfile` is provided for containerized deployment.

```bash
docker build -t semantic-search .
# runs on port 8000 inside container
docker run -p 8000:8000 semantic-search
```

Your application will be accessible at `http://localhost:8000`.

## 🗂️ Dataset Preprocessing

The dataset folder `twenty_newsgroups/` is assumed to be arranged with
20 subdirectories (one per newsgroup) containing text files.  The loader:

1. Recursively walks through each category folder.
2. Reads files using `latin1` encoding to avoid decoding issues.
3. Cleans the text by normalizing line endings, collapsing repeated
   blank lines, and stripping whitespace.
4. Discards documents shorter than 50 characters to filter out noise.

This simple pipeline yields clean, usable text for embedding.

## 🔗 Embedding Choice

We use the `all-MiniLM-L6-v2` model from [sentence-transformers](https://www.sbert.net/).
It produces 384‑dimensional vectors rapidly and with good semantic
quality.  The model is small, enabling fast startup and low memory usage—
important for an assignment-scale service.

## 🔮 Fuzzy Clustering Explanation

Rather than hard assignments (e.g. KMeans), we train a Gaussian Mixture
Model (GMM) on the document embeddings.  GMM outputs a probability vector
for each document, reflecting the idea that a piece of text may belong to
multiple topics.  The service uses the highest-probability component as
the "dominant" cluster for reporting and caching.

## 💾 Semantic Cache Design

A custom in-memory cache stores objects containing:

* original query text
* query embedding
* the search result (the top document returned by FAISS)
* the cluster ID assigned to the query

When a new query arrives we compute cosine similarity with every cached
embedding.  If the highest similarity exceeds a threshold (default
0.85) the cache returns a hit.  Otherwise, the query is forwarded to the
vector store and the result is cached.

### ⚖️ Threshold Trade-offs

* **Higher threshold (e.g. 0.9+)**: fewer false hits, but more misses and
  less reuse of results.
* **Lower threshold (e.g. 0.7)**: more aggressive reuse but risk of
  returning stale / loosely-related results.

## 🚀 Running the System

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# place the `twenty_newsgroups` folder in the project root or adjust
# the path in `data/dataset_loader.py` accordingly.

uvicorn api.main:app --reload
```

Once running, the API has three endpoints:

* `POST /query` – submit a text query and receive a cached or computed
  result along with cache metadata and cluster information.
* `GET /cache/stats` – retrieve hit/miss statistics.
* `DELETE /cache` – flush the cache and reset statistics.

The service is designed to run correctly on Ubuntu Linux with Python
3.10+ and can be easily extended for larger datasets or external
vector stores.
