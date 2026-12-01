"""Wrapper around the saved Polyvore pair scorer (notebook 04), for configuration MV+P only.

Model: scikit-learn pipeline (StandardScaler + LogisticRegression, C = 0.001) trained on
Polyvore training outfits, real pairs vs same-category fake pairs, on NEUTRAL name text
(colour, gender and, on FPI, brand words removed).
Features of a pair: [e_a * e_b, |e_a - e_b|] (both symmetric, so score(a, b) == score(b, a)).
Output: the model's decision value (log-odds of "real pair") for each pair.

Only the MV+P configuration loads this model; the pool sampler and the other configurations
never import this module.
"""
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NEUTRAL_MODEL = ROOT / "data" / "processed" / "pair_scorer_polyvore_neutral.joblib"


def pair_features(emb_a, emb_b):
    return np.hstack([emb_a * emb_b, np.abs(emb_a - emb_b)])


class PairScorer:
    def __init__(self, model, embeddings):
        """model: a fitted estimator with decision_function; embeddings: (n_products, d) array,
        row i = catalogue row i (for FPI: the neutral name embeddings)."""
        expected = getattr(model, "n_features_in_", None)
        if expected is not None and expected != 2 * embeddings.shape[1]:
            raise ValueError(f"model expects {expected} features, embeddings give {2 * embeddings.shape[1]}")
        self.model = model
        self.embeddings = embeddings

    @classmethod
    def load(cls, embeddings, model_path=NEUTRAL_MODEL):
        return cls(joblib.load(model_path), embeddings)

    def __call__(self, rows_a, rows_b):
        rows_a, rows_b = np.asarray(rows_a), np.asarray(rows_b)
        if rows_a.shape != rows_b.shape:
            raise ValueError("rows_a and rows_b must have the same length")
        feats = pair_features(self.embeddings[rows_a], self.embeddings[rows_b])
        return self.model.decision_function(feats)