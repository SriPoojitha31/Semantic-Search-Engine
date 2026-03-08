import os
from typing import List, Tuple


def load_dataset(data_path: str) -> Tuple[List[str], List[int], List[str]]:
    """
    Load text documents from the 20 Newsgroups dataset.

    Each subfolder under `data_path` is treated as a category label. The function
    walks the directory tree recursively, reads all files, cleans the text, and
    filters out very short documents.

    Cleaning steps:
    * Remove documents with fewer than 50 characters.
    * Collapse excessive newlines (more than two in a row).
    * Strip leading/trailing whitespace.

    Args:
        data_path: path to the root of the downloaded twenty_newsgroups folder.

    Returns:
        documents: list of cleaned document strings
        labels: list of integer labels corresponding to each document
        label_names: list of folder names (category names) in discovery order
    """
    documents: List[str] = []
    labels: List[int] = []
    label_names: List[str] = []

    # iterate over category directories (non-recursive) to establish label order
    for label_idx, folder in enumerate(sorted(os.listdir(data_path))):
        folder_path = os.path.join(data_path, folder)
        if not os.path.isdir(folder_path):
            continue
        label_names.append(folder)

        # recursively walk inside each category directory
        for root, _, files in os.walk(folder_path):
            for file_name in files:
                file_path = os.path.join(root, file_name)
                try:
                    with open(file_path, "r", encoding="latin1") as f:
                        text = f.read()
                except Exception:
                    # skip binary or problematic files
                    continue

                # unify line endings and collapse excessive blank lines
                text = text.replace("\r\n", "\n")
                while "\n\n\n" in text:
                    text = text.replace("\n\n\n", "\n\n")
                text = text.strip()

                if len(text) < 50:
                    continue

                documents.append(text)
                labels.append(label_idx)

    return documents, labels, label_names