"""Quick script to run clustering and visualization on the dataset."""
from data.dataset_loader import load_dataset
from embeddings.embedder import Embedder
from clustering.fuzzy_cluster import FuzzyCluster
from analysis.cluster_visualization import visualize_clusters


def main():
    data_path = "twenty_newsgroups"
    docs, labels, label_names = load_dataset(data_path)
    embedder = Embedder()
    embeddings = embedder.embed(docs)
    clusterer = FuzzyCluster(n_clusters=len(label_names))
    clusterer.fit(embeddings)
    visualize_clusters(embeddings, clusterer)


if __name__ == "__main__":
    main()