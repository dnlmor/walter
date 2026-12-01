"""Ranking of the shared candidate pool.

1. order_by_score (increment 4): order by score, seeded random tie-breaking.
2. select_top_k (increment 5): final selection, one product name per result list. The same
   selection is applied to every configuration, R0 included. Visual diversity is measured in
   notebook 05 (src/evaluation/metrics.py), not enforced, so that no image information enters M.

Tie rule: scores are compared after rounding to TIE_DECIMALS decimal places, so tiny
floating-point differences (the scores are weighted sums of percentiles: 0.1 + 0.2 vs 0.3)
never decide the order. Ties are ordered by the pool's "tiebreak" column, a random permutation drawn
once per brief and shared by every configuration. No other score is ever used to break a tie.
"""
import numpy as np
import pandas as pd

TIE_DECIMALS = 9


def order_by_score(scores, tiebreak, decimals=TIE_DECIMALS):
    """Pool indices sorted best first: higher score first, ties by ascending tiebreak value.

    scores and tiebreak are Series on the same index (the pool's index).
    """
    if not scores.index.equals(tiebreak.index):
        raise ValueError("scores and tiebreak must share the same index")
    if scores.isna().any():
        raise ValueError("scores contain NaN")
    if tiebreak.duplicated().any():
        raise ValueError("tiebreak values must be unique")
    bucket = np.round(scores.to_numpy(dtype=float), decimals)
    frame = pd.DataFrame({"bucket": bucket, "tiebreak": tiebreak.to_numpy()}, index=scores.index)
    return list(frame.sort_values(["bucket", "tiebreak"], ascending=[False, True]).index)


def tied_with_kth(scores, k=5, decimals=TIE_DECIMALS):
    """How many candidates have a score tied with (or above) the k-th best: a diagnostic of how
    much of the top k is decided by the random tie-break."""
    rounded = np.round(scores.to_numpy(dtype=float), decimals)
    kth = np.sort(rounded)[::-1][k - 1]
    return int((rounded >= kth).sum())


# ---------------------------------------------------------------- final selection (increment 5)

NON_SLOT_COLUMNS = ("price", "tiebreak")


def normalise_names(catalogue, column="productDisplayName"):
    """Product name used by the selection rule: trimmed and lower-case.

    Missing, empty or whitespace-only names fall back to "id:<catalogue row>", so two unnamed
    products never count as the same name.
    """
    raw = catalogue[column]
    cleaned = raw.where(raw.notna(), "").astype(str).str.strip().str.lower()
    fallback = "id:" + catalogue.index.astype(str)
    return cleaned.where(cleaned != "", fallback)


def select_top_k(order, pool, names, k=5):
    """Final selection: walk the ranked candidates best first and keep an outfit only if none of
    its product names was already used by a kept outfit (and no name repeats inside it).

    order: pool indices, best first (from order_by_score or r0_order). The order is never
           changed: an outfit is only ever skipped, never moved. No score is read here.
    pool:  the shared pool; its slot columns are every column except price and tiebreak.
    names: normalised names indexed by catalogue row (normalise_names).
    Returns (kept pool indices in rank order, number of candidates examined). The list is shorter
    than k when the pool runs out; it is never filled by relaxing the rule.
    """
    slots = [c for c in pool.columns if c not in NON_SLOT_COLUMNS]
    used, kept, examined = set(), [], 0
    for idx in order:
        examined += 1
        outfit_names = [names.loc[row] for row in pool.loc[idx, slots]]
        if len(set(outfit_names)) < len(outfit_names) or used.intersection(outfit_names):
            continue
        kept.append(idx)
        used.update(outfit_names)
        if len(kept) == k:
            break
    return kept, examined
