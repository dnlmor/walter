"""Load the cleaned FPI catalogue and its CLIP embeddings, and check that they line up."""
from pathlib import Path

import numpy as np
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

EMBEDDING_FILES = {
    "image": "fpi_image_embeddings.npy",
    "name": "fpi_text_embeddings_name.npy",
    "name+attrs": "fpi_text_embeddings_name_attrs.npy",
    "neutral": "fpi_text_embeddings_neutral.npy",
}


def load_catalogue(processed_dir=PROCESSED_DIR):
    """Return (catalogue, embeddings). Row i of every embedding array is row i of the catalogue."""
    processed_dir = Path(processed_dir)
    catalogue = pd.read_csv(processed_dir / "catalogue_fpi.csv")

    ids = np.load(processed_dir / "fpi_embedding_ids.npy")
    if not (ids == catalogue["id"].to_numpy()).all():
        raise ValueError("embedding rows do not match the catalogue order")

    embeddings = {}
    for name, filename in EMBEDDING_FILES.items():
        path = processed_dir / filename
        if not path.exists():
            continue
        array = np.load(path)
        if array.shape != (len(catalogue), 512):
            raise ValueError(f"{filename} has shape {array.shape}, expected {(len(catalogue), 512)}")
        embeddings[name] = array
    return catalogue, embeddings