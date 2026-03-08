import numpy as np
from sklearn.mixture import GaussianMixture
from typing import Tuple


class FuzzyCluster:
    """Wrapper around sklearn's GaussianMixture for soft clustering.

    We use a Gaussian Mixture Model (GMM) instead of hard clustering algorithms
    like KMeans because documents may naturally belong to multiple topics or
    exhibit overlapping semantics.  GMM provides probabilistic membership
    scores for each component, allowing us to query the dominant cluster while
    acknowledging ambiguity.
    """

    def __init__(self, n_clusters: int = 10):
        self.n_clusters = n_clusters
        self.model: GaussianMixture | None = None

    def fit(self, embeddings: np.ndarray) -> None:
        """Train the GMM on a matrix of embeddings.

        Args:
            embeddings: shape (n_samples, dim)
        """
        self.model = GaussianMixture(n_components=self.n_clusters,
                                     covariance_type='full',
                                     random_state=42)
        self.model.fit(embeddings)

    def predict_proba(self, embedding: np.ndarray) -> Tuple[int, np.ndarray]:
        """Return the most probable cluster and full probability vector.

        Args:
            embedding: a single vector of shape (dim,)
        Returns:
            dominant_cluster: index of the highest probability component
            cluster_probabilities: array shape (n_clusters,)
        """
        if self.model is None:
            raise ValueError("Model has not been fitted yet")
        probs = self.model.predict_proba(embedding.reshape(1, -1))[0]
        dominant = int(np.argmax(probs))
        return dominant, probs
