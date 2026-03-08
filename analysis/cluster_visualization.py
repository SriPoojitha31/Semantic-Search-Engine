import matplotlib.pyplot as plt
import numpy as np
from typing import Any

import umap


def visualize_clusters(embeddings: np.ndarray, cluster_model: Any) -> None:
    """Reduce embeddings to 2D using UMAP and plot colored by cluster.

    The function uses the provided GaussianMixture-based cluster_model to
    compute the dominant cluster for each embedding.  UMAP produces a
    low-dimensional projection suitable for visualization.

    The resulting scatter plot is saved as `cluster_visualization.png` in the
    current working directory.
    """
    # reduce dimensionality
    n_samples = embeddings.shape[0]
    if n_samples < 3:
        # not enough points for UMAP; simple scatter of first two dims
        reduced = embeddings[:, :2] if embeddings.shape[1] >= 2 else np.hstack((embeddings, np.zeros((n_samples, 1))))
    else:
        reducer = umap.UMAP(n_components=2, random_state=42)
        try:
            reduced = reducer.fit_transform(embeddings)
        except Exception as e:
            # fallback to principal components if UMAP fails
            from sklearn.decomposition import PCA
            reduced = PCA(n_components=2).fit_transform(embeddings)

    # determine cluster for each point.  The pipeline-level
    # `predict_proba` expects a single vector, so we call the underlying
    # GaussianMixture model directly when operating on the full batch.
    if hasattr(cluster_model, 'model'):
        probs = cluster_model.model.predict_proba(embeddings)
    else:
        # fallback in case a raw sklearn model was passed
        probs = cluster_model.predict_proba(embeddings)
    dominant = np.argmax(probs, axis=1)

    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=dominant, cmap='tab20', s=5)
    plt.title('Cluster visualization (UMAP projection)')
    plt.xlabel('UMAP 1')
    plt.ylabel('UMAP 2')
    # cluster_model.n_clusters is defined in our wrapper
    n_clusters = getattr(cluster_model, 'n_clusters', None)
    if n_clusters is None and hasattr(cluster_model, 'model'):
        n_clusters = cluster_model.model.n_components
    plt.colorbar(scatter, ticks=range(n_clusters), label='Cluster ID')
    plt.tight_layout()
    plt.savefig('cluster_visualization.png')
    plt.close()