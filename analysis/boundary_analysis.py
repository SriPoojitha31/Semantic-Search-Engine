import numpy as np
from typing import List, Tuple, Any


def find_boundary_documents(embeddings: np.ndarray, docs: List[str], cluster_model: Any, top_n: int = 20) -> List[Tuple[str, np.ndarray]]:
    """Identify documents located near cluster boundaries.

    A document is considered "ambiguous" if its top two cluster membership
    probabilities are close to each other.  Such documents often lie on the
    boundary between topics and can be useful for analysis or manual review.

    Args:
        embeddings: array of shape (n_samples, dim)
        docs: list of original document texts
        cluster_model: fitted GaussianMixture model with `predict_proba`
        top_n: number of ambiguous documents to return

    Returns:
        List of tuples (document_text, prob_vector) sorted by smallest gap
        between the highest and second-highest probability.
    """
    # obtain probability matrix for all documents. The wrapper
    # predict_proba handles only single samples, so use the underlying
    # GaussianMixture model directly for batch computation.
    if hasattr(cluster_model, 'model'):
        probs = cluster_model.model.predict_proba(embeddings)
    else:
        probs = cluster_model.predict_proba(embeddings)
    # compute difference between first and second largest probabilities
    sorted_probs = -np.sort(-probs, axis=1)  # descending sort
    gaps = sorted_probs[:, 0] - sorted_probs[:, 1]
    # smaller gaps indicate higher ambiguity
    indices = np.argsort(gaps)[:top_n]

    results: List[Tuple[str, np.ndarray]] = []
    for idx in indices:
        results.append((docs[idx], probs[idx]))
    return results


if __name__ == "__main__":
    # ensure root of project is on python path when run as script
    import sys
    import os
    sys.path.append(os.getcwd())
    # quick demo using same pipeline as run_analysis
    from data.dataset_loader import load_dataset
    from embeddings.embedder import Embedder
    from clustering.fuzzy_cluster import FuzzyCluster

    data_path = "twenty_newsgroups"
    docs, labels, label_names = load_dataset(data_path)
    embedder = Embedder()
    embeddings = embedder.embed(docs)
    clusterer = FuzzyCluster(n_clusters=len(label_names))
    clusterer.fit(embeddings)

    ambiguous = find_boundary_documents(embeddings, docs, clusterer, top_n=20)
    print("Top ambiguous documents and their probability vectors:")
    for doc, prob in ambiguous:
        print(doc[:200].replace("\n", " "), "=>", prob)
