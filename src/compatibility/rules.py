"""Explicit compatibility rules (increment 2: colour and formality).

COLOUR

The colour rule turns the catalogue's baseColour into a family plus a neutral flag
(configs/colour_families.json) and scores a PAIR of items:

    1. either colour unknown (Multi or missing)  -> pair_scores["unknown"]           (0.50)
    2. either colour neutral                      -> pair_scores["neutral"]           (1.00)
    3. both in the same family                    -> pair_scores["same_family"]       (0.75)
    4. otherwise                                  -> pair_scores["different_family"]  (0.25)

The order matters: "unknown" is checked first, so a missing colour can never get the neutral
score just because the other item is neutral.

FORMALITY (configs/formality.json)
Each product gets a level from 1 (sporty) to 4 (formal):
    initial level = the level of its `usage`, or its article type's default level when usage is
                    Ethnic, Travel or missing
    final level   = the initial level, raised to the article type's minimum and lowered to its
                    maximum (for example Heels at least 2, Flip Flops at most 2)
Both levels and the provenance (which rule set them) are kept, for error analysis.
An outfit scores 1 - (highest level - lowest level) / (max_level - min_level): it measures the
spread of formality inside the outfit, NOT whether the outfit suits the brief's occasion
(that is the context score of increment 3).

All of these are hand-written styling heuristics, not learned probabilities. They are tested
for consistency here; whether they help is measured only by the blind ratings of notebook 05.
"""
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
COLOUR_CONFIG = CONFIGS / "colour_families.json"
FORMALITY_CONFIG = CONFIGS / "formality.json"
SCORE_KEYS = ("unknown", "neutral", "same_family", "different_family")


@dataclass(frozen=True)
class ColourInfo:
    family: str
    neutral: bool
    unknown: bool


def _reject_duplicate_keys(pairs):
    # json.load silently keeps the LAST value of a repeated key; a colour listed twice
    # would then belong to whichever family came last. We refuse such a file instead.
    keys = [k for k, _ in pairs]
    duplicates = {k for k in keys if keys.count(k) > 1}
    if duplicates:
        raise ValueError(f"duplicate keys in the colour config: {sorted(duplicates)}")
    return dict(pairs)


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return value is pd.NA or (isinstance(value, str) and value.strip() == "")


class ColourRules:
    def __init__(self, config):
        families = list(config["families"])
        unknown_family = config["unknown_family"]
        scores = dict(config["pair_scores"])

        if unknown_family not in families:
            raise ValueError("unknown_family must be one of the families")
        if set(scores) != set(SCORE_KEYS):
            raise ValueError(f"pair_scores must have exactly the keys {SCORE_KEYS}")
        if not all(0.0 <= float(v) <= 1.0 for v in scores.values()):
            raise ValueError("every pair score must be between 0 and 1")

        self.colours = {}
        for colour, entry in config["colours"].items():
            family, neutral = entry["family"], entry["neutral"]
            if family not in families:
                raise ValueError(f"{colour!r} has an undefined family {family!r}")
            if not isinstance(neutral, bool):
                raise ValueError(f"{colour!r}: neutral must be true or false")
            if family == unknown_family and neutral:
                raise ValueError(f"{colour!r} is unknown and cannot be neutral")
            self.colours[colour] = ColourInfo(family, neutral, family == unknown_family)

        self.families = families
        self.unknown_family = unknown_family
        self.scores = {k: float(v) for k, v in scores.items()}
        self._unknown = ColourInfo(unknown_family, False, True)

    @classmethod
    def from_json(cls, path=COLOUR_CONFIG):
        with open(Path(path), encoding="utf-8") as f:
            return cls(json.load(f, object_pairs_hook=_reject_duplicate_keys))

    def info(self, colour):
        """Family and flags of one baseColour value. Missing values are unknown.

        A colour that is not in the config raises a KeyError on purpose: a new or misspelled
        colour must be added to the config, not silently treated as unknown.
        """
        if _is_missing(colour):
            return self._unknown
        if colour not in self.colours:
            raise KeyError(f"colour {colour!r} is not in the colour config")
        return self.colours[colour]

    def pair_score(self, colour_a, colour_b):
        a, b = self.info(colour_a), self.info(colour_b)
        if a.unknown or b.unknown:
            return self.scores["unknown"]
        if a.neutral or b.neutral:
            return self.scores["neutral"]
        if a.family == b.family:
            return self.scores["same_family"]
        return self.scores["different_family"]

    def outfit_score(self, colours):
        """Mean pair score over all pairs of the outfit's items (NaN for fewer than 2 items).

        With our templates (2 or 3 items) "all pairs" is the fixed pair set of the template,
        so an outfit is not penalised for having more items.
        """
        pairs = list(combinations(list(colours), 2))
        if not pairs:
            return float("nan")
        return sum(self.pair_score(a, b) for a, b in pairs) / len(pairs)

    def score_table(self):
        """Pair score for every pair of known colours, plus a missing value, as a DataFrame."""
        labels = list(self.colours) + [None]
        table = pd.DataFrame(
            [[self.pair_score(a, b) for b in labels] for a in labels],
            index=[str(x) if x is not None else "(missing)" for x in labels],
            columns=[str(x) if x is not None else "(missing)" for x in labels],
        )
        return table


class FormalityRules:
    def __init__(self, config):
        self.min_level, self.max_level = int(config["min_level"]), int(config["max_level"])
        if self.max_level <= self.min_level:
            raise ValueError("max_level must be above min_level")
        valid = range(self.min_level, self.max_level + 1)

        self.usage_levels = {k: int(v) for k, v in config["usage_levels"].items()}
        self.usage_default = set(config["usage_use_article_default"])
        self.defaults = {k: int(v) for k, v in config["article_defaults"].items()}
        self.article_min = {k: int(v) for k, v in config.get("article_min", {}).items()}
        self.article_max = {k: int(v) for k, v in config.get("article_max", {}).items()}

        overlap = set(self.usage_levels) & self.usage_default
        if overlap:
            raise ValueError(f"usage values both mapped and sent to the default: {sorted(overlap)}")
        for name, table in [("usage_levels", self.usage_levels), ("article_defaults", self.defaults),
                            ("article_min", self.article_min), ("article_max", self.article_max)]:
            bad = {k: v for k, v in table.items() if v not in valid}
            if bad:
                raise ValueError(f"{name}: levels outside {self.min_level}-{self.max_level}: {bad}")
        for limits in (self.article_min, self.article_max):
            unknown = set(limits) - set(self.defaults)
            if unknown:
                raise ValueError(f"limits for article types without a default: {sorted(unknown)}")
        for article in set(self.article_min) & set(self.article_max):
            if self.article_min[article] > self.article_max[article]:
                raise ValueError(f"{article}: minimum above maximum")
        for article, level in self.defaults.items():
            if self._clip(article, level) != level:
                raise ValueError(f"{article}: its default level breaks its own min/max limit")

    @classmethod
    def from_json(cls, path=FORMALITY_CONFIG):
        with open(Path(path), encoding="utf-8") as f:
            return cls(json.load(f, object_pairs_hook=_reject_duplicate_keys))

    def _clip(self, article, level):
        level = max(level, self.article_min.get(article, level))
        return min(level, self.article_max.get(article, level))

    def level(self, article_type, usage):
        """Return (initial level, source, final level, constraint) for one product.

        source is "usage" or "article_default"; constraint is None, "min" or "max".
        Unknown article types and unexpected usage values raise a KeyError (never a silent guess).
        """
        if article_type not in self.defaults:
            raise KeyError(f"article type {article_type!r} has no default formality level")
        if _is_missing(usage) or usage in self.usage_default:
            initial, source = self.defaults[article_type], "article_default"
        elif usage in self.usage_levels:
            initial, source = self.usage_levels[usage], "usage"
        else:
            raise KeyError(f"usage value {usage!r} is not in the formality config")
        final = self._clip(article_type, initial)
        constraint = None if final == initial else ("min" if final > initial else "max")
        return initial, source, final, constraint

    def annotate(self, catalogue):
        """Return a DataFrame (same index as the catalogue) with formality_initial,
        formality_source, formality_final and formality_constraint.

        Every article type of the rows passed in must have a default level; if not, a ValueError
        lists the missing ones. Pass only the slots you use (e.g. drop "ethnic_deferred").
        """
        missing = sorted(set(catalogue["articleType"].dropna()) - set(self.defaults))
        if missing or catalogue["articleType"].isna().any():
            raise ValueError(f"article types without a formality default: {missing}")
        rows = [self.level(a, u) for a, u in zip(catalogue["articleType"], catalogue["usage"])]
        out = pd.DataFrame(rows, index=catalogue.index,
                           columns=["formality_initial", "formality_source",
                                    "formality_final", "formality_constraint"])
        return out

    def outfit_score(self, levels):
        """1 - (highest - lowest) / (max_level - min_level); NaN for fewer than 2 items."""
        levels = list(levels)
        if len(levels) < 2:
            return float("nan")
        return 1 - (max(levels) - min(levels)) / (self.max_level - self.min_level)
