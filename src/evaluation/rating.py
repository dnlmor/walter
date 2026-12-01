"""Pooling and blinding for the outfit ratings (reports/05_protocol.md, section 5).

Flow:
1. build_rating_sheet(results) -> sheet, key, repeats
   - sheet: what the rater sees (no configuration, no rank)
   - key: which configuration produced which outfit at which rank (do NOT open before rating ends)
   - repeats: the hidden repeated outfits used to measure rating consistency
2. the rater fills the "rating" column of the sheet with 0, 1 or 2
3. collect_ratings(rated_sheet, key, repeats) -> ratings per configuration, pool per brief, consistency
"""
import numpy as np
import pandas as pd

VALID_RATINGS = {0, 1, 2}


def outfit_key(product_ids):
    """Order-free identity of an outfit, so the same outfit from two configurations is rated once."""
    return ";".join(str(i) for i in sorted(int(i) for i in product_ids))


def build_rating_sheet(results, repeat_share=0.10, seed=0):
    """Pool, deduplicate and shuffle the outfits of all configurations.

    results: {config: {brief_id: [outfit, outfit, ...]}} with outfits in rank order and each
             outfit a sequence of product ids.
    Returns (sheet, key, repeats) as DataFrames.
    """
    rng = np.random.default_rng(seed)

    key_rows = []
    for config, by_brief in results.items():
        for brief_id, outfits in by_brief.items():
            for rank, outfit in enumerate(outfits, start=1):
                key_rows.append({"brief_id": brief_id, "outfit": outfit_key(outfit),
                                 "config": config, "rank": rank})
    key = pd.DataFrame(key_rows, columns=["brief_id", "outfit", "config", "rank"])
    if key.duplicated(["brief_id", "config", "outfit"]).any():
        raise ValueError("a configuration returned the same outfit twice for one brief")

    unique = key[["brief_id", "outfit"]].drop_duplicates()
    brief_order = list(unique["brief_id"].unique())
    rng.shuffle(brief_order)
    ordered = []
    for brief_id in brief_order:
        outfits = list(unique.loc[unique["brief_id"] == brief_id, "outfit"])
        rng.shuffle(outfits)
        ordered += [(brief_id, o) for o in outfits]

    n_repeat = int(round(repeat_share * len(ordered)))
    repeat_idx = rng.choice(len(ordered), size=n_repeat, replace=False) if n_repeat else []
    repeated = [ordered[i] for i in repeat_idx]

    all_rows = ordered + repeated
    width = len(str(len(all_rows)))
    ids = [f"R{n:0{width}d}" for n in range(1, len(all_rows) + 1)]
    sheet = pd.DataFrame({
        "rating_id": ids,
        "brief_id": [b for b, _ in all_rows],
        "outfit": [o for _, o in all_rows],
        "rating": pd.array([pd.NA] * len(all_rows), dtype="Int64"),
    })

    first_id = {pair: rid for pair, rid in zip(ordered, ids[:len(ordered)])}
    repeats = pd.DataFrame({
        "rating_id": ids[len(ordered):],
        "repeat_of": [first_id[pair] for pair in repeated],
    })
    key = key.merge(sheet.iloc[:len(ordered)][["rating_id", "brief_id", "outfit"]],
                    on=["brief_id", "outfit"], how="left")
    return sheet, key[["rating_id", "brief_id", "outfit", "config", "rank"]], repeats


def collect_ratings(rated_sheet, key, repeats):
    """Check the ratings and turn them into lists per configuration and brief.

    Returns (ratings_by_config, pool_by_brief, consistency):
    - ratings_by_config: {config: {brief_id: [rating at rank 1, rank 2, ...]}}
    - pool_by_brief: {brief_id: [first rating of every unique outfit]}  (used as NDCG's ideal list)
    - consistency: one row per repeated outfit with its first and second rating
    """
    sheet = rated_sheet.set_index("rating_id")
    ratings = sheet["rating"]
    if ratings.isna().any():
        raise ValueError(f"{int(ratings.isna().sum())} outfits have no rating yet")
    bad = ~ratings.astype(int).isin(VALID_RATINGS)
    if bad.any():
        raise ValueError(f"ratings must be 0, 1 or 2; check {list(ratings.index[bad])[:5]}")

    first = sheet.drop(index=repeats["rating_id"])
    pool_by_brief = {b: list(g["rating"].astype(int)) for b, g in first.groupby("brief_id")}

    rated_key = key.merge(first["rating"].astype(int).rename("rating"),
                          left_on="rating_id", right_index=True, how="left")
    ratings_by_config = {}
    for (config, brief_id), g in rated_key.sort_values("rank").groupby(["config", "brief_id"], sort=False):
        ratings_by_config.setdefault(config, {})[brief_id] = list(g["rating"])

    consistency = repeats.assign(
        first_rating=ratings.loc[repeats["repeat_of"]].astype(int).to_numpy(),
        second_rating=ratings.loc[repeats["rating_id"]].astype(int).to_numpy(),
    )
    return ratings_by_config, pool_by_brief, consistency
