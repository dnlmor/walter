"""Shared candidate pool (increment 4).

For each brief, a uniform random sample of N distinct feasible outfits is drawn ONCE, with a seed
derived from the brief id. Every configuration (R0, M, V, MV, MV+P) ranks exactly this pool, so
differences between configurations come from the ranking, not from how candidates were chosen.

What the sampler may use: the brief, the hard filters, the budget, the outfit template.
What it never uses: any score (M, V, P) or embedding. This module imports none of them.

Sampling method: draw one product uniformly from each slot's feasible pool, keep the outfit if its
total price fits the budget, drop repeated outfits, repeat until N distinct outfits exist. This
gives a uniform sample without replacement of all feasible outfits. If N distinct outfits cannot
be found, the sampler raises an error instead of silently returning fewer.

The pool also carries a "tiebreak" column: a random permutation (same seed) used by every
configuration to order outfits whose scores are tied.
"""
import zlib

import numpy as np
import pandas as pd

from src.recommendation.filters import feasible_pools

POOL_SIZE = 5000
BASE_SEED = 20261201


def brief_seed(brief_id, base_seed=BASE_SEED, purpose="pool"):
    """Deterministic seed from the brief id (crc32, not Python's hash(), which changes per run)."""
    return (base_seed + zlib.crc32(f"{brief_id}|{purpose}".encode("utf-8"))) % (2**32)


def sample_candidate_pool(catalogue, brief, n=POOL_SIZE, base_seed=BASE_SEED, max_draws_factor=50):
    """Return a DataFrame of n distinct feasible outfits: one column per slot (catalogue row),
    plus "price" (outfit total) and "tiebreak" (0..n-1, a random permutation).

    The catalogue index must be 0..len-1, so that index values are embedding rows.
    """
    if not catalogue.index.equals(pd.RangeIndex(len(catalogue))):
        raise ValueError("catalogue index must be 0..n-1 (catalogue row = embedding row)")
    pools = feasible_pools(catalogue, brief)
    slots = list(brief.slots)
    if any(len(pools[s]) == 0 for s in slots):
        raise ValueError(f"brief {brief.brief_id!r} has an empty slot pool")

    rows = {s: pools[s].index.to_numpy() for s in slots}
    prices = {s: pools[s]["price"].to_numpy(dtype=float) for s in slots}
    n_combinations = np.prod([float(len(rows[s])) for s in slots])
    if n_combinations < n:
        raise ValueError(f"only {int(n_combinations)} combinations exist, {n} requested")

    rng = np.random.default_rng(brief_seed(brief.brief_id, base_seed, "pool"))
    budget = np.inf if brief.budget is None else float(brief.budget)
    seen, kept, draws = set(), [], 0
    batch = 4 * n
    while len(kept) < n:
        if draws >= max_draws_factor * n:
            raise RuntimeError(f"brief {brief.brief_id!r}: only {len(kept)} distinct feasible outfits "
                               f"after {draws} draws ({n} requested)")
        pick = {s: rng.integers(0, len(rows[s]), size=batch) for s in slots}
        total = sum(prices[s][pick[s]] for s in slots)
        draws += batch
        for j in np.flatnonzero(total <= budget):
            outfit = tuple(int(rows[s][pick[s][j]]) for s in slots)
            if outfit not in seen:
                seen.add(outfit)
                kept.append(outfit)
                if len(kept) == n:
                    break

    pool = pd.DataFrame(kept, columns=slots)
    pool["price"] = sum(catalogue["price"].to_numpy(dtype=float)[pool[s].to_numpy()] for s in slots)
    tb_rng = np.random.default_rng(brief_seed(brief.brief_id, base_seed, "tiebreak"))
    pool["tiebreak"] = tb_rng.permutation(n)
    pool.attrs["draws"] = draws
    return pool


def r0_order(pool, brief_id, base_seed=BASE_SEED):
    """R0: a random order of the whole pool (seeded per brief), using no score.

    It goes through the same final selection (ranking.select_top_k) as every other configuration.
    """
    rng = np.random.default_rng(brief_seed(brief_id, base_seed, "R0"))
    return list(rng.permutation(pool.index.to_numpy()))


def pool_report(pool, catalogue, brief):
    """Diagnostics of one pool: size, duplicates, product coverage per slot, budget use."""
    slots = list(brief.slots)
    feasible = feasible_pools(catalogue, brief)
    report = {
        "brief_id": brief.brief_id,
        "template": brief.template,
        "outfits": len(pool),
        "duplicate_outfits": int(pool.duplicated(slots).sum()),
        "draws": pool.attrs.get("draws"),
    }
    for s in slots:
        counts = pool[s].value_counts()
        report[f"{s}_unique"] = int(counts.size)
        report[f"{s}_coverage"] = round(counts.size / len(feasible[s]), 3)
        report[f"{s}_max_repeats"] = int(counts.max())
    if brief.budget is not None:
        use = pool["price"] / brief.budget
        report["budget_use_median"] = round(float(use.median()), 3)
        report["budget_use_max"] = round(float(use.max()), 3)
    return report
