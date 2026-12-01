from pathlib import Path

import pandas as pd
import pytest

from src.recommendation.briefs import OCCASIONS, Brief, brief_from_dict, load_briefs
from src.recommendation.filters import feasible_pools

ROOT = Path(__file__).resolve().parents[1]
BRIEF_FILES = [ROOT / "configs" / "briefs_dev.json", ROOT / "configs" / "briefs_test.json"]
CATALOGUE = ROOT / "data" / "processed" / "catalogue_fpi.csv"


def test_slots_follow_the_template():
    assert Brief("Men").slots == ("top", "bottom", "shoes")
    assert Brief("Women", template="one_piece_shoes").slots == ("one_piece", "shoes")


@pytest.mark.parametrize("kwargs", [
    {"gender": "Kids"},
    {"gender": "Men", "template": "one_piece_shoes"},
    {"gender": "Men", "occasion": "wedding"},
    {"gender": "Men", "budget": 0},
    {"gender": "Men", "budget_tier": "huge"},
    {"gender": "Men", "exclude_colours": "Red"},
])
def test_invalid_briefs_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Brief(**kwargs)


def test_brief_from_dict_turns_lists_into_tuples():
    b = brief_from_dict({"id": "X1", "gender": "Women", "budget": 4000, "occasion": "party",
                         "template": "one_piece_shoes", "exclude_colours": ["Pink"]})
    assert b.exclude_colours == ("Pink",) and b.brief_id == "X1" and b.slots == ("one_piece", "shoes")


@pytest.mark.parametrize("path", BRIEF_FILES, ids=lambda p: p.name)
def test_brief_files_load(path):
    briefs = load_briefs(path)
    assert briefs and all(b.occasion in OCCASIONS and b.budget for b in briefs)


def test_test_set_is_balanced_as_the_protocol_says():
    briefs = load_briefs(BRIEF_FILES[1])
    assert len(briefs) == 20
    assert sum(b.gender == "Men" for b in briefs) == 10
    for occ in OCCASIONS:
        assert sum(b.occasion == occ for b in briefs) == 4


def test_dev_and_test_ids_do_not_overlap():
    dev, test = (load_briefs(p) for p in BRIEF_FILES)
    assert not {b.brief_id for b in dev} & {b.brief_id for b in test}


@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available (data is not in the repository)")
@pytest.mark.parametrize("path", BRIEF_FILES, ids=lambda p: p.name)
def test_every_brief_is_feasible_on_the_real_catalogue(path):
    catalogue = pd.read_csv(CATALOGUE)
    for b in load_briefs(path):
        pools = feasible_pools(catalogue, b)
        assert all(len(p) > 0 for p in pools.values()), b.brief_id
