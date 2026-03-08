from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List


class Embedder:
    """Wrapper around a sentence-transformers model.

    The `all-MiniLM-L6-v2` model is chosen because it strikes a good balance
    between speed, memory footprint, and semantic quality.  It produces
    384‑dimensional embeddings that are fast to compute and work well for
    semantic similarity tasks, making it a natural choice for a lightweight
    search service.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # load the model once and reuse it for all embeddings
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> np.ndarray:
        """Compute embeddings for a list of texts.

        Args:
            texts: sequence of strings to embed
        Returns:
            2‑D numpy array of shape (len(texts), embedding_dim)
        """
        # convert_to_numpy=True ensures we always get numpy arrays which are
        # convenient for FAISS and other downstream numeric operations.
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return embeddings
