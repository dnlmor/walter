"""Outfit scoring (increment 3). Pure functions: no CLIP model, no file reading except the config.

Vocabulary
- catalogue row: the integer position of a product in the catalogue (same row in every embedding).
- outfits: a DataFrame with one column per slot of the brief's template (e.g. top, bottom, shoes),
  each cell a catalogue row. All configurations score the SAME outfits for a brief.

Components (each one value per outfit, higher = better)
- occasion  (metadata): mean over slots of the item's occasion fit
- colour    (metadata): ColourRules.outfit_score of the items' baseColour
- formality (metadata): FormalityRules.outfit_score of the items' final formality levels
- image     (image)   : mean over slots of the item's image percentile within its slot's feasible pool
- P         (names)   : mean over the template's fixed pairs of the neutral pair-scorer output

Combination (configs/scoring.json "weights")
- every component is turned into a percentile among the brief's candidate outfits
- a configuration is a weighted sum of percentiles; when a configuration is itself used as a part
  of another (M and V inside MV, MV inside MV+P) it is turned into a percentile again first, so
  every weighted part is on the same 0-1 scale.

Percentile convention: higher = better; equal raw scores get the same (average) percentile;
a single candidate, or all candidates tied, get 0.5.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommendation.briefs import OCCASIONS, TEMPLATES

SCORING_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "scoring.json"
METADATA_PARTS = ("occasion", "colour", "formality")


# ---------------------------------------------------------------- config

def load_scoring_config(path=SCORING_CONFIG):
    with open(Path(path), encoding="utf-8") as f:
        config = json.load(f)
    validate_scoring_config(config)
    return config


def validate_scoring_config(config):
    if set(config["occasions"]) != set(OCCASIONS):
        raise ValueError(f"occasions must be exactly {OCCASIONS}")
    lo, hi = config["formality_scale"]["min"], config["formality_scale"]["max"]
    for name, occ in config["occasions"].items():
        if not lo <= occ["target_formality"] <= hi:
            raise ValueError(f"{name}: target formality outside {lo}-{hi}")
        if not occ["prompts"]:
            raise ValueError(f"{name}: at least one prompt is needed")
        excluded = occ.get("excluded_article_types", [])
        if not isinstance(excluded, list) or not all(isinstance(a, str) for a in excluded):
            raise ValueError(f"{name}: excluded_article_types must be a list of article types")
    for name, parts in config["weights"].items():
        if any(w < 0 for w in parts.values()) or not np.isclose(sum(parts.values()), 1.0):
            raise ValueError(f"weights of {name} must be non-negative and sum to 1")
    q = config["query"]
    if q["prompt_weight"] < 0 or q["brief_text_weight"] < 0 or q["prompt_weight"] + q["brief_text_weight"] == 0:
        raise ValueError("query weights must be non-negative and not both 0")
    for template, pairs in config["pair_scorer"]["template_pairs"].items():
        slots = set(TEMPLATES[template])
        if not all(a in slots and b in slots and a != b for a, b in pairs):
            raise ValueError(f"pairs of {template} must use two different slots of the template")


# ---------------------------------------------------------------- percentiles

def percentile(scores):
    """Tie-aware percentile rank in [0, 1]; higher raw score -> higher percentile.

    Equal scores share their average rank. One candidate, or all tied, -> 0.5.
    Accepts a Series (index kept) or an array.
    """
    s = pd.Series(scores, dtype=float) if not isinstance(scores, pd.Series) else scores.astype(float)
    if s.isna().any():
        raise ValueError("scores contain NaN; fix the input instead of ranking it")
    n = len(s)
    if n == 0:
        return s
    if n == 1:
        return pd.Series(0.5, index=s.index)
    return (s.rank(method="average") - 1) / (n - 1)


# ---------------------------------------------------------------- metadata parts

def occasion_fit(items, occasion, config):
    """Occasion fit of each product for one occasion.

    items: DataFrame with columns articleType, usage, attr_occasion, formality_final.
    Rules, in this order:
    1. restriction: if the article type is in the occasion's excluded_article_types -> 0.0
       (e.g. flip flops for office, smart casual, party), whatever the labels say;
    2. documented OR rule: 1.0 if the usage label OR the Occasion attribute explicitly matches;
    3. otherwise 1 - |formality_final - target| / (max - min).
    Returns a DataFrame (same index) with fit, match_source ("occasion_restriction", "usage",
    "occasion_attr", "both" or "formality_distance") and labels_disagree (both labels mapped, to
    DIFFERENT occasions).
    """
    occ = config["occasions"][occasion]
    lo, hi = config["formality_scale"]["min"], config["formality_scale"]["max"]
    usage_match = items["usage"].isin(occ["usage_labels"])
    attr_match = items["attr_occasion"].isin(occ["occasion_labels"])

    usage_occ = items["usage"].map(_label_to_occasion(config, "usage_labels"))
    attr_occ = items["attr_occasion"].map(_label_to_occasion(config, "occasion_labels"))
    disagree = usage_occ.notna() & attr_occ.notna() & (usage_occ != attr_occ)

    distance_fit = 1 - (items["formality_final"].astype(float) - occ["target_formality"]).abs() / (hi - lo)
    restricted = items["articleType"].isin(occ.get("excluded_article_types", []))
    fit = distance_fit.where(~(usage_match | attr_match), 1.0).where(~restricted, 0.0)
    source = np.select([restricted, usage_match & attr_match, usage_match, attr_match],
                       ["occasion_restriction", "both", "usage", "occasion_attr"], default="formality_distance")
    return pd.DataFrame({"fit": fit, "match_source": source, "labels_disagree": disagree}, index=items.index)


def _label_to_occasion(config, key):
    return {label: name for name, occ in config["occasions"].items() for label in occ[key]}


def metadata_components(outfits, items, occasion, config, colour_rules, formality_rules):
    """occasion, colour and formality components for each outfit.

    items: metadata ONLY (columns articleType, baseColour, usage, attr_occasion, formality_final), indexed by
    catalogue row. No embedding is passed in, so M cannot use image information.
    """
    fit = occasion_fit(items, occasion, config)["fit"]
    slots = list(outfits.columns)
    occ_score = np.mean([fit.loc[outfits[s]].to_numpy() for s in slots], axis=0)
    colours = np.column_stack([items["baseColour"].loc[outfits[s]].to_numpy(dtype=object) for s in slots])
    levels = np.column_stack([items["formality_final"].loc[outfits[s]].to_numpy() for s in slots])
    return pd.DataFrame({
        "occasion": occ_score,
        "colour": [colour_rules.outfit_score(row) for row in colours],
        "formality": [formality_rules.outfit_score(row) for row in levels],
    }, index=outfits.index)


# ---------------------------------------------------------------- image part

def build_query(prompt_embeddings, brief_text_embedding, config):
    """Unit-length CLIP text query: normalise, average the prompts, weight with the brief text."""
    p = _unit(np.asarray(prompt_embeddings, dtype=float))
    prompt_mean = _unit(p.mean(axis=0))
    q = config["query"]
    if brief_text_embedding is None:
        combined = prompt_mean
    else:
        combined = q["prompt_weight"] * prompt_mean + q["brief_text_weight"] * _unit(np.asarray(brief_text_embedding, dtype=float))
    return _unit(combined)


def _unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("cannot normalise a zero vector")
    return x / norm


def slot_image_percentiles(feasible_rows_by_slot, image_embeddings, query):
    """For each slot, the image percentile of every product of the slot's FEASIBLE pool.

    The pool is the slot's products after the hard filters and the budget pruning
    (filters.feasible_pools), the same for every configuration. Returns {slot: Series by row}.
    """
    out = {}
    for slot, rows in feasible_rows_by_slot.items():
        rows = np.asarray(rows)
        cos = image_embeddings[rows] @ query
        out[slot] = percentile(pd.Series(cos, index=rows))
    return out


def image_component(outfits, slot_percentiles):
    """Mean over slots of the item's image percentile. Uses no catalogue metadata."""
    per_slot = [slot_percentiles[s].loc[outfits[s]].to_numpy() for s in outfits.columns]
    return pd.Series(np.mean(per_slot, axis=0), index=outfits.index, name="image")


# ---------------------------------------------------------------- pair-scorer part

def pair_component(outfits, template, config, pair_scores):
    """Mean over the template's fixed pairs of pair_scores(rows_a, rows_b) (an array per pair).

    pair_scores is a function, so this module does not need scikit-learn; the wrapper around the
    saved Polyvore model comes in increment 4 (src/compatibility/pair_scorer.py).
    """
    pairs = config["pair_scorer"]["template_pairs"][template]
    values = [np.asarray(pair_scores(outfits[a].to_numpy(), outfits[b].to_numpy()), dtype=float) for a, b in pairs]
    return pd.Series(np.mean(values, axis=0), index=outfits.index, name="P")


# ---------------------------------------------------------------- combination

def combine(components, config_name, config):
    """Score of one configuration for every candidate outfit (higher = better).

    components: DataFrame with the leaf columns (occasion, colour, formality, image, P), one row per
    candidate outfit of ONE brief. Leaves are percentiled; a configuration used as a part of
    another is percentiled again before weighting.
    """
    weights = config["weights"][config_name]
    total = pd.Series(0.0, index=components.index)
    for part, w in weights.items():
        if part in config["weights"]:
            value = percentile(combine(components, part, config))
        elif part in components.columns:
            value = percentile(components[part])
        else:
            raise KeyError(f"component {part!r} is missing")
        total += w * value
    return total


def budget_use(outfits, prices, budget):
    """Diagnostic only (not a score): outfit price divided by the budget."""
    total = sum(prices.loc[outfits[s]].to_numpy() for s in outfits.columns)
    return pd.Series(total / budget, index=outfits.index, name="budget_use")
