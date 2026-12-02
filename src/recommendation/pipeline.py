"""Run one brief end to end: shared pool -> score components -> 5 configurations -> final selection.

The same function is used for the development briefs (notebook 05, section 2) and, once
everything is frozen, for the test briefs. It does not load anything itself: the caller passes
the catalogue, the embeddings, the rules, the CLIP query of the brief and (for MV+P) the pair
scorer, so that each input is visible in the notebook.
"""
import numpy as np
import pandas as pd

from src.evaluation.metrics import distinct_item_share, mean_outfit_distance
from src.recommendation.filters import feasible_pools
from src.recommendation.outfits import POOL_SIZE, r0_order, sample_candidate_pool
from src.recommendation.ranking import order_by_score, select_top_k, tied_with_kth
from src.recommendation.scoring import (combine, image_component, metadata_components,
                                        pair_component, slot_image_percentiles)

CONFIGS = ("R0", "M", "V", "MV", "MV+P")
COMPONENTS = ("occasion", "colour", "formality", "image", "P")


def item_metadata(catalogue, formality_rules):
    """Metadata used by M (no embedding): colour, labels and formality, indexed by catalogue row.
    Ethnic wear is left out (out of scope, and it has no formality default)."""
    used = catalogue[catalogue["slot"] != "ethnic_deferred"]
    return pd.concat([used[["articleType", "baseColour", "usage", "attr_occasion"]], formality_rules.annotate(used)], axis=1)


def run_brief(brief, catalogue, items, image_embeddings, query, config, colour_rules,
              formality_rules, names, pair_scorer=None, k=5, pool_size=POOL_SIZE):
    """Return (pool, components, results) for one brief.

    results[config] = {"outfits": [pool index, ...], "examined": int, "tied_with_kth": int or None,
                       "scores": Series or None}
    """
    pool = sample_candidate_pool(catalogue, brief, n=pool_size)
    slots = list(brief.slots)
    outfits = pool[slots]

    components = metadata_components(outfits, items, brief.occasion, config, colour_rules, formality_rules)
    feasible = feasible_pools(catalogue, brief)
    pct = slot_image_percentiles({s: feasible[s].index for s in slots}, image_embeddings, query)
    components["image"] = image_component(outfits, pct)
    if pair_scorer is not None:
        components["P"] = pair_component(outfits, brief.template, config, pair_scorer)

    results = {}
    for name in CONFIGS:
        if name == "MV+P" and pair_scorer is None:
            continue
        if name == "R0":
            scores, order, ties = None, r0_order(pool, brief.brief_id), None
        else:
            scores = combine(components, name, config)
            order, ties = order_by_score(scores, pool["tiebreak"]), tied_with_kth(scores, k)
        kept, examined = select_top_k(order, pool, names, k)
        results[name] = {"outfits": kept, "examined": examined, "tied_with_kth": ties, "scores": scores}
    return pool, components, results


def summarise(brief, pool, components, results, image_embeddings, k=5):
    """One row per configuration: how deep the selection went, ties, budget use, diversity and the
    mean raw components of the selected outfits (descriptive diagnostics, not quality scores)."""
    slots = list(brief.slots)
    rows = []
    for name, r in results.items():
        kept = r["outfits"]
        outfit_rows = [tuple(int(x) for x in pool.loc[i, slots]) for i in kept]
        row = {
            "brief_id": brief.brief_id, "brief_occasion": brief.occasion, "config": name,
            "n_outfits": len(kept), "examined": r["examined"], "tied_with_kth": r["tied_with_kth"],
            "budget_use": round(float(pool.loc[kept, "price"].mean() / brief.budget), 3) if kept else np.nan,
            "distinct_items": distinct_item_share(outfit_rows),
            "image_distance": round(mean_outfit_distance(outfit_rows, {i: i for o in outfit_rows for i in o},
                                                         image_embeddings), 3),
        }
        for c in COMPONENTS:
            if c in components.columns:
                row[c] = round(float(components.loc[kept, c].mean()), 3) if kept else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def agreement(results):
    """Share of outfits two configurations have in common in their final lists (Jaccard)."""
    names = list(results)
    table = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            sa, sb = set(results[a]["outfits"]), set(results[b]["outfits"])
            table.loc[a, b] = len(sa & sb) / len(sa | sb) if sa | sb else np.nan
    return table
