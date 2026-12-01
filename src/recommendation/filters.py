"""Hard filters. They remove products completely: a score can never bring a filtered product back."""
import numpy as np

# Brief lives in briefs.py; it is imported here so that
# "from src.recommendation.filters import Brief" keeps working.
from src.recommendation.briefs import Brief  # noqa: F401

# Name markers of children's products that the age-group filter missed (about 4 products).
# "girl" and "boy" are deliberately NOT included: they appear in adult product names too.
KIDS_NAME_PATTERN = r"\bkids?\b|kidswear|\bkd\b"


def candidate_pool(catalogue, brief, slot):
    """Products of one slot that pass every hard filter except the budget."""
    mask = (catalogue["slot"] == slot) & catalogue["gender"].isin([brief.gender, "Unisex"])
    mask &= ~catalogue["productDisplayName"].fillna("").str.contains(KIDS_NAME_PATTERN, case=False, regex=True)
    if brief.exclude_colours:
        mask &= ~catalogue["baseColour"].isin(list(brief.exclude_colours))
    if brief.exclude_article_types:
        mask &= ~catalogue["articleType"].isin(list(brief.exclude_article_types))
    return catalogue[mask]


def feasible_pools(catalogue, brief):
    """One pool per slot, pruned by the budget.

    A product can only be in an affordable outfit if its price, plus the cheapest product of every
    other slot, fits the budget. If even the cheapest outfit is too expensive, every pool is empty.
    """
    pools = {slot: candidate_pool(catalogue, brief, slot) for slot in brief.slots}
    if brief.budget is None:
        return pools

    cheapest = {slot: (pool["price"].min() if len(pool) else np.inf) for slot, pool in pools.items()}
    total_min = sum(cheapest.values())
    if total_min > brief.budget:
        return {slot: pool.iloc[0:0] for slot, pool in pools.items()}

    return {
        slot: pool[pool["price"] <= brief.budget - (total_min - cheapest[slot])]
        for slot, pool in pools.items()
    }