import copy
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.compatibility.rules import COLOUR_CONFIG, ColourRules

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "data" / "processed" / "catalogue_fpi.csv"


@pytest.fixture(scope="module")
def rules():
    return ColourRules.from_json()


@pytest.fixture(scope="module")
def config():
    with open(COLOUR_CONFIG, encoding="utf-8") as f:
        return json.load(f)


# ---------- the mapping ----------

def test_the_config_holds_the_46_catalogue_colours(rules):
    assert len(rules.colours) == 46


@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available")
def test_every_catalogue_colour_maps_to_exactly_one_family(rules):
    colours = pd.read_csv(CATALOGUE)["baseColour"]
    for c in colours.dropna().unique():
        assert rules.info(c).family in rules.families
    assert set(colours.dropna().unique()) == set(rules.colours)


def test_the_approved_special_cases(rules):
    assert rules.info("Navy Blue").family == "blue"
    assert rules.info("Navy Blue").neutral
    assert not rules.info("Blue").neutral
    assert rules.info("Steel").family == "grey" and rules.info("Steel").neutral
    for c in ["Silver", "Gold", "Bronze", "Copper", "Metallic"]:
        assert rules.info(c).family == "metallic" and rules.info(c).neutral


def test_unknown_values_are_never_neutral(rules):
    for value in ["Multi", None, float("nan"), np.nan, pd.NA, "", "  "]:
        info = rules.info(value)
        assert info.unknown and not info.neutral and info.family == "unknown"


def test_an_unseen_colour_raises_instead_of_becoming_unknown(rules):
    with pytest.raises(KeyError):
        rules.info("Blu")


# ---------- the pair scores ----------

@pytest.mark.parametrize("a, b, expected", [
    ("Black", "Red", 1.00),          # neutral
    ("Navy Blue", "Red", 1.00),      # Navy is neutral
    ("Navy Blue", "Blue", 1.00),     # neutral wins over same family
    ("Gold", "Pink", 1.00),          # metallic is neutral
    ("Black", "White", 1.00),
    ("Red", "Maroon", 0.75),         # same non-neutral family
    ("Blue", "Teal", 0.75),
    ("Red", "Green", 0.25),          # different non-neutral families
    ("Pink", "Purple", 0.25),
    ("Multi", "Red", 0.50),          # unknown
    ("Multi", "Multi", 0.50),
])
def test_pair_scores(rules, a, b, expected):
    assert rules.pair_score(a, b) == expected


@pytest.mark.parametrize("neutral", ["Black", "White", "Navy Blue", "Steel", "Gold", "Beige"])
@pytest.mark.parametrize("unknown", ["Multi", None, float("nan"), ""])
def test_unknown_takes_precedence_over_neutral(rules, neutral, unknown):
    assert rules.pair_score(unknown, neutral) == 0.5
    assert rules.pair_score(neutral, unknown) == 0.5


def test_scores_are_symmetric_and_take_only_the_four_values(rules):
    values = list(rules.colours) + [None]
    allowed = set(rules.scores.values())
    for a, b in product(values, repeat=2):
        s = rules.pair_score(a, b)
        assert s == rules.pair_score(b, a)
        assert s in allowed and 0.0 <= s <= 1.0


def test_score_table_is_symmetric(rules):
    table = rules.score_table()
    assert table.shape == (47, 47)
    assert (table.to_numpy() == table.to_numpy().T).all()


def test_outfit_score_is_the_mean_over_pairs(rules):
    # Black-Red 1.0, Black-Green 1.0, Red-Green 0.25
    assert rules.outfit_score(["Black", "Red", "Green"]) == pytest.approx(2.25 / 3)
    assert rules.outfit_score(["Red", "Maroon"]) == 0.75
    assert math.isnan(rules.outfit_score(["Red"]))


# ---------- the config is checked when loaded ----------

def test_duplicate_colours_in_the_file_are_rejected(tmp_path, config):
    text = json.dumps(config)
    text = text.replace('"Black": {"family": "black", "neutral": true}',
                        '"Black": {"family": "black", "neutral": true}, "Black": {"family": "red", "neutral": false}')
    path = tmp_path / "dup.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="duplicate"):
        ColourRules.from_json(path)


@pytest.mark.parametrize("break_it", [
    lambda c: c["colours"]["Red"].update(family="crimson"),
    lambda c: c["colours"]["Multi"].update(neutral=True),
    lambda c: c["colours"]["Red"].update(neutral="yes"),
    lambda c: c["pair_scores"].update(neutral=1.5),
    lambda c: c["pair_scores"].pop("unknown"),
])
def test_invalid_configs_are_rejected(config, break_it):
    broken = copy.deepcopy(config)
    break_it(broken)
    with pytest.raises(ValueError):
        ColourRules(broken)
