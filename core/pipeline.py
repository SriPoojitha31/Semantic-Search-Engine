from typing import Optional, Tuple
import numpy as np

from embeddings.embedder import Embedder
from vector_db.faiss_store import VectorStore
from clustering.fuzzy_cluster import FuzzyCluster
from cache.semantic_cache import SemanticCache


class SemanticSearchPipeline:
    """Encapsulates the components of the semantic search system.

    This class separates ML logic from the API layer, making the pipeline more
    testable and easier to reuse in other contexts (CLI, batch jobs, etc.).
    """

    def __init__(self,
                 embedder: Embedder,
                 vector_store: VectorStore,
                 cluster_model: FuzzyCluster,
                 cache: SemanticCache):
        self.embedder = embedder
        self.vector_store = vector_store
        self.cluster_model = cluster_model
        self.cache = cache

    def query(self, text: str, k: int = 1) -> Tuple[bool, Optional[str], float, str, int]:
        """Run a single text query through the full pipeline.

        Returns:
            cache_hit: whether the answer came from cache
            matched_query: original cached query (or None)
            similarity_score: cosine similarity of cache hit (0 on miss)
            result: the document text returned from FAISS or cache
            dominant_cluster: the cluster assigned to the query
        """
        emb = self.embedder.embed([text])[0]
        # determine cluster id even before cache lookup to route correctly
        dominant_cluster, _ = self.cluster_model.predict_proba(emb)

        hit, entry, sim = self.cache.lookup(emb, cluster_id=dominant_cluster)
        if hit and entry is not None:
            return True, entry.query, sim, entry.result, entry.cluster_id

        # otherwise perform vector search
        results = self.vector_store.search(emb, k=k)
        if not results:
            # return empty result, though API may raise
            return False, None, 0.0, "", dominant_cluster
        result_doc, _ = results[0]
        # store in cache grouped by cluster
        self.cache.store(text, emb, result_doc, dominant_cluster)
        return False, None, sim, result_doc, dominant_cluster
