from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from data.dataset_loader import load_dataset
from embeddings.embedder import Embedder
from vector_db.faiss_store import VectorStore
from clustering.fuzzy_cluster import FuzzyCluster
from cache.semantic_cache import SemanticCache
from core.pipeline import SemanticSearchPipeline

import numpy as np


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    cache_hit: bool
    matched_query: Optional[str] = None
    similarity_score: float
    result: str
    dominant_cluster: int


app = FastAPI(title="Semantic Search with Fuzzy Clustering and Cache")


@app.on_event("startup")
async def startup_event():
    # load and preprocess dataset
    data_path = "twenty_newsgroups"
    documents, labels, label_names = load_dataset(data_path)
    app.state.documents = documents
    app.state.labels = labels
    app.state.label_names = label_names

    # compute embeddings for all documents once at startup
    embedder = Embedder()
    embeddings = embedder.embed(documents)

    # build FAISS index
    dim = embeddings.shape[1]
    store = VectorStore(dim)
    store.add(embeddings, documents)

    # train fuzzy clustering model on the document embeddings
    n_clusters = len(label_names)
    clusterer = FuzzyCluster(n_clusters=n_clusters)
    clusterer.fit(embeddings)

    # initialize semantic cache
    cache = SemanticCache()

    # combine into pipeline
    pipeline = SemanticSearchPipeline(embedder, store, clusterer, cache)
    app.state.pipeline = pipeline
    # also keep direct references for stats endpoints
    app.state.cache = cache


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """Handle semantic search requests by delegating to the pipeline."""
    pipeline: SemanticSearchPipeline = app.state.pipeline
    cache_hit, matched_query, sim, result_doc, dom_cluster = pipeline.query(req.query)
    # the pipeline handles caching and vector search
    return QueryResponse(
        query=req.query,
        cache_hit=cache_hit,
        matched_query=matched_query,
        similarity_score=sim,
        result=result_doc,
        dominant_cluster=dom_cluster,
    )


@app.get("/cache/stats")
async def cache_stats():
    return app.state.cache.stats()


@app.delete("/cache")
async def clear_cache():
    app.state.cache.clear()
    return {"message": "cache cleared"}
