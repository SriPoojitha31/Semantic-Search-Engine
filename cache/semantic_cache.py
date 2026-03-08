import numpy as np
from typing import Optional, List, Dict
from collections import defaultdict


class CacheEntry:
    def __init__(self, query: str, embedding: np.ndarray, result: str, cluster_id: int):
        self.query = query
        self.embedding = embedding
        self.result = result
        self.cluster_id = cluster_id


class SemanticCache:
    """In-memory semantic cache using cosine similarity thresholding and
    cluster routing.

    To improve lookup efficiency as the cache grows, entries are grouped by
    their associated cluster_id.  When looking up a query we only compare
    against entries that share the same dominant cluster.  This reduces
    complexity from O(N) to O(N_k) where N_k is the number of entries in a
    particular cluster, which is valuable in production when many queries are
    cached.
    """

    def __init__(self, threshold: float = 0.85):
        # mapping from cluster_id to list of CacheEntry
        self.entries: Dict[int, List[CacheEntry]] = defaultdict(list)
        self.threshold = threshold
        self.hit_count = 0
        self.miss_count = 0

    def cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0:
            return 0.0
        return float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))

    def lookup(self, query_embedding: np.ndarray, cluster_id: Optional[int] = None) -> tuple[bool, Optional[CacheEntry], float]:
        """Search the cache within a specific cluster for a close embedding.

        Args:
            query_embedding: the embedding of the incoming query
            cluster_id: if provided, restrict search to this cluster; if None,
                search all clusters (fallback behavior).

        Returns:
            cache_hit: whether a matching entry was found
            matched_entry: the entry if hit, else None
            similarity_score: similarity of the best candidate (0 if none)
        """
        candidates: List[CacheEntry] = []
        if cluster_id is not None:
            candidates = self.entries.get(cluster_id, [])
        else:
            # fallback to all entries if cluster not specified
            for lst in self.entries.values():
                candidates.extend(lst)

        best_sim = -1.0
        best_entry: Optional[CacheEntry] = None
        for entry in candidates:
            sim = self.cosine_similarity(query_embedding, entry.embedding)
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        if best_entry is not None and best_sim >= self.threshold:
            self.hit_count += 1
            return True, best_entry, best_sim
        else:
            self.miss_count += 1
            return False, None, best_sim if best_entry is not None else 0.0

    def store(self, query: str, embedding: np.ndarray, result: str, cluster_id: int) -> None:
        """Insert a new entry into the cache under its cluster bucket."""
        self.entries[cluster_id].append(CacheEntry(query, embedding, result, cluster_id))

    def stats(self) -> Dict[str, float]:
        total = sum(len(lst) for lst in self.entries.values())
        hit_rate = (
            self.hit_count / (self.hit_count + self.miss_count)
            if (self.hit_count + self.miss_count) > 0
            else 0.0
        )
        return {
            "total_entries": total,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
            "hit_rate": hit_rate,
        }

    def clear(self) -> None:
        """Flush all cached entries and reset counters."""
        self.entries = defaultdict(list)
        self.hit_count = 0
        self.miss_count = 0
