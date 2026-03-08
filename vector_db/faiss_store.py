import faiss
import numpy as np
from typing import List, Tuple


class VectorStore:
    """Simple FAISS-backed store holding embeddings and original documents.

    The index used is IndexFlatL2, which performs brute-force L2 comparisons.
    For a dataset of moderate size like 20 Newsgroups this is acceptable and
    keeps the implementation straightforward.
    """

    def __init__(self, dim: int):
        self.dim = dim
        # FAISS expects float32 vectors
        self.index = faiss.IndexFlatL2(dim)
        self.docs: List[str] = []

    def add(self, embeddings: np.ndarray, docs: List[str]) -> None:
        """Add a batch of vectors and corresponding documents to the store.

        Args:
            embeddings: numpy array of shape (n, dim)
            docs: list of strings with length n
        """
        assert embeddings.shape[0] == len(docs), "embeddings/docs length mismatch"
        vecs = embeddings.astype('float32')
        self.index.add(vecs)
        self.docs.extend(docs)

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Return the top-k documents for a query vector.

        Args:
            query_vector: single vector of shape (dim,) or (1, dim)
            k: number of neighbours to return
        Returns:
            List of tuples (document, distance). Distances are squared L2.
        """
        q = query_vector.reshape(1, -1).astype('float32')
        distances, indices = self.index.search(q, k)
        results: List[Tuple[str, float]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.docs):
                results.append((self.docs[idx], float(dist)))
        return results
