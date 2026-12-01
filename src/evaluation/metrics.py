"""Ranking metrics and paired bootstrap for the blind-rating evaluation (notebook 05).

Ratings use the 0/1/2 scale of reports/05_protocol.md. A list of ratings is always in the
system's rank order (position 1 first).
"""
import numpy as np
import pandas as pd


def precision_at_k(ratings, k=5, relevant_min=2):
    """Share of the first k positions holding a relevant outfit.

    If a configuration returned fewer than k outfits, the missing positions count as not
    relevant (the denominator stays k), so returning nothing is never rewarded.
    """
    top = np.asarray(ratings[:k], dtype=float)
    return float((top >= relevant_min).sum() / k)


def dcg(gains):
    gains = np.asarray(gains, dtype=float)
    positions = np.arange(1, len(gains) + 1)
    return float((gains / np.log2(positions + 1)).sum())


def ndcg_at_k(ratings, pool_ratings, k=5):
    """NDCG@k with the ideal list taken from ALL rated outfits of the brief (the pool).

    Using the pool, not the configuration's own list, matters: otherwise a configuration
    returning five mediocre outfits would get a perfect score. Gains are the ratings (0, 1, 2).
    Returns NaN when no outfit in the pool has a rating above 0 (the brief cannot separate
    configurations).
    """
    ideal = dcg(sorted(pool_ratings, reverse=True)[:k])
    if ideal == 0:
        return float("nan")
    return dcg(list(ratings[:k])) / ideal


def per_brief_scores(ratings_by_config, pool_by_brief, k=5):
    """One row per (configuration, brief) with P@k (rating 2), P@k (rating >= 1) and NDCG@k.

    Every brief of the pool gets a row for every configuration; a configuration that returned
    nothing for a brief gets an empty list (scores 0), so failures are not silently dropped.
    """
    rows = []
    for config, by_brief in ratings_by_config.items():
        for brief_id in pool_by_brief:
            ratings = by_brief.get(brief_id, [])
            rows.append({
                "config": config,
                "brief_id": brief_id,
                "n_returned": len(ratings),
                f"P@{k}": precision_at_k(ratings, k, relevant_min=2),
                f"P@{k} (>=1)": precision_at_k(ratings, k, relevant_min=1),
                f"NDCG@{k}": ndcg_at_k(ratings, pool_by_brief[brief_id], k),
            })
    return pd.DataFrame(rows)


def paired_bootstrap(a, b, n_boot=10_000, seed=0, ci=0.95):
    """Mean of (a - b) over briefs, with a percentile bootstrap interval that resamples briefs.

    a and b are per-brief scores of two configurations, aligned on the same briefs.
    Briefs where either score is NaN are dropped (their number is returned).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same length (same briefs, same order)")
    keep = ~np.isnan(a) & ~np.isnan(b)
    diff = a[keep] - b[keep]
    if len(diff) == 0:
        raise ValueError("no brief has a score for both configurations")
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    tail = (1 - ci) / 2 * 100
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(boot, tail)),
        "ci_high": float(np.percentile(boot, 100 - tail)),
        "share_a_better": float((diff > 0).mean()),
        "n_briefs": int(len(diff)),
        "n_dropped": int((~keep).sum()),
    }


def distinct_item_share(outfits):
    """Distinct products divided by item slots in a result list (1.0 = no product repeated)."""
    items = [i for outfit in outfits for i in outfit]
    return len(set(items)) / len(items) if items else float("nan")


def mean_outfit_distance(outfits, row_of, embeddings):
    """Mean cosine distance between the outfits of one result list.

    Each outfit is represented by the normalised mean of its items' embeddings.
    row_of maps a product id to its row in `embeddings` (rows have unit length).
    Returns NaN for fewer than two outfits.
    """
    if len(outfits) < 2:
        return float("nan")
    vecs = np.stack([embeddings[[row_of[i] for i in outfit]].mean(axis=0) for outfit in outfits])
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    sims = vecs @ vecs.T
    n = len(outfits)
    return float(1 - (sims.sum() - n) / (n * (n - 1)))
