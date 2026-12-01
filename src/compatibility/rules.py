"""Explicit compatibility rules (increment 2: colour).

The colour rule turns the catalogue's baseColour into a family plus a neutral flag
(configs/colour_families.json) and scores a PAIR of items:

    1. either colour unknown (Multi or missing)  -> pair_scores["unknown"]           (0.50)
    2. either colour neutral                      -> pair_scores["neutral"]           (1.00)
    3. both in the same family                    -> pair_scores["same_family"]       (0.75)
    4. otherwise                                  -> pair_scores["different_family"]  (0.25)

The order matters: "unknown" is checked first, so a missing colour can never get the neutral
score just because the other item is neutral.

These are hand-written styling heuristics, not learned probabilities. They are tested for
consistency here; whether they help is measured only by the blind ratings of notebook 05.
"""
import json
import math
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import pandas as pd

COLOUR_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "colour_families.json"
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
