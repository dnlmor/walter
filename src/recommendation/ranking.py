"""Ranking of the shared candidate pool.

Increment 4 part: ordering by score with seeded random tie-breaking.
Increment 5 will add: one product per name in a result list, and the diversity rule.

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