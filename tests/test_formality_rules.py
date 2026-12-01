import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.compatibility.rules import FORMALITY_CONFIG, FormalityRules

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "data" / "processed" / "catalogue_fpi.csv"
SLOTS_USED = ["top", "bottom", "shoes", "one_piece", "outerwear", "accessory"]


@pytest.fixture(scope="module")
def rules():
    return FormalityRules.from_json()


@pytest.fixture(scope="module")
def config():
    with open(FORMALITY_CONFIG, encoding="utf-8") as f:
        return json.load(f)


# ---------- product levels ----------

@pytest.mark.parametrize("usage, expected", [
    ("Sports", 1), ("Casual", 2), ("Smart Casual", 3), ("Party", 3), ("Formal", 4),
])
def test_usage_sets_the_initial_level(rules, usage, expected):
    initial, source, final, constraint = rules.level("Tshirts", usage)
    assert (initial, source, final, constraint) == (expected, "usage", expected, None)


@pytest.mark.parametrize("usage", ["Ethnic", "Travel", None, float("nan"), np.nan, pd.NA, ""])
def test_ethnic_travel_and_missing_use_the_article_default(rules, usage):
    assert rules.level("Trousers", usage) == (3, "article_default", 3, None)


@pytest.mark.parametrize("article, usage, initial, final, constraint", [
    ("Heels", "Casual", 2, 2, None),          # minimum 2: already satisfied
    ("Heels", "Sports", 1, 2, "min"),
    ("Formal Shoes", "Casual", 2, 3, "min"),
    ("Blazers", "Casual", 2, 3, "min"),
    ("Flip Flops", "Formal", 4, 2, "max"),
    ("Shorts", "Smart Casual", 3, 2, "max"),
    ("Sports Shoes", "Formal", 4, 2, "max"),
    ("Track Pants", "Casual", 2, 2, None),     # maximum 2: already satisfied
])
def test_article_limits_override_usage_and_are_recorded(rules, article, usage, initial, final, constraint):
    got = rules.level(article, usage)
    assert got == (initial, "usage", final, constraint)


def test_unknown_article_type_or_usage_raises(rules):
    with pytest.raises(KeyError):
        rules.level("Kurtas", "Casual")       # ethnic wear is not mapped on purpose
    with pytest.raises(KeyError):
        rules.level("Tshirts", "Wedding")


# ---------- the real catalogue ----------

@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available")
def test_every_article_type_in_the_used_slots_has_a_default(rules):
    cat = pd.read_csv(CATALOGUE)
    used = cat[cat["slot"].isin(SLOTS_USED)]
    assert set(used["articleType"]) <= set(rules.defaults)
    out = rules.annotate(used)
    assert out["formality_final"].between(1, 4).all()
    assert set(out["formality_source"]) <= {"usage", "article_default"}
    assert set(out["formality_constraint"].dropna()) <= {"min", "max"}


@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available")
def test_annotate_flags_unmapped_article_types(rules):
    cat = pd.read_csv(CATALOGUE)
    with pytest.raises(ValueError, match="Kurtas"):
        rules.annotate(cat)                    # includes ethnic_deferred


def test_annotate_keeps_the_index_and_both_levels(rules):
    cat = pd.DataFrame({"articleType": ["Heels", "Jeans"], "usage": ["Sports", None]}, index=[10, 20])
    out = rules.annotate(cat)
    assert list(out.index) == [10, 20]
    assert out.loc[10].tolist() == [1, "usage", 2, "min"]
    assert out.loc[20, "formality_source"] == "article_default" and out.loc[20, "formality_final"] == 2


# ---------- outfit score ----------

@pytest.mark.parametrize("levels, expected", [
    ([2, 2, 2], 1.0), ([2, 2, 3], 2 / 3), ([2, 3, 3], 2 / 3), ([1, 2, 3], 1 / 3), ([1, 4], 0.0), ([4, 1], 0.0),
])
def test_outfit_score(rules, levels, expected):
    assert rules.outfit_score(levels) == pytest.approx(expected)


def test_outfit_score_is_order_free_and_bounded(rules):
    for levels in [[1, 2], [3, 1, 4], [2, 2]]:
        s = rules.outfit_score(levels)
        assert s == rules.outfit_score(levels[::-1]) and 0.0 <= s <= 1.0
    assert math.isnan(rules.outfit_score([3]))


# ---------- the config is checked when loaded ----------

@pytest.mark.parametrize("break_it", [
    lambda c: c["usage_levels"].update(Casual=5),
    lambda c: c["article_defaults"].update(Jeans=0),
    lambda c: c["article_min"].update(Kurtas=3),             # limit without a default
    lambda c: c["article_max"].update(Heels=1),              # Heels min 2 > max 1
    lambda c: c["article_defaults"].update({"Flip Flops": 3}),  # default breaks its own max 2
    lambda c: c["usage_use_article_default"].append("Casual"),
])
def test_invalid_configs_are_rejected(config, break_it):
    broken = copy.deepcopy(config)
    break_it(broken)
    with pytest.raises(ValueError):
        FormalityRules(broken)
