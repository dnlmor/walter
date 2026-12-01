import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.recommendation import ranking
from src.recommendation.briefs import load_briefs
from src.recommendation.outfits import r0_order, sample_candidate_pool
from src.recommendation.ranking import normalise_names, select_top_k

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "data" / "processed" / "catalogue_fpi.csv"


def names_of(values):
    return normalise_names(pd.DataFrame({"productDisplayName": values}))


def make_pool(rows):
    pool = pd.DataFrame(rows, columns=["top", "bottom", "shoes"])
    pool["price"] = 0.0
    pool["tiebreak"] = range(len(pool))
    return pool


# ---------- name normalisation ----------

def test_names_ignore_case_and_surrounding_spaces():
    n = names_of(["Nike Men Black Tshirt", "  nike men black TSHIRT "])
    assert n.iloc[0] == n.iloc[1] == "nike men black tshirt"


@pytest.mark.parametrize("missing", [None, np.nan, "", "   "])
def test_missing_names_fall_back_to_the_id_and_never_collide(missing):
    n = names_of([missing, missing, "A"])
    assert n.tolist() == ["id:0", "id:1", "a"]


# ---------- selection ----------

NAMES = names_of(["t0", "t1", "T0 ", "b0", "b1", "b2", "s0", "s1", "s2", "s3"])
#                  0     1     2      3     4     5     6     7     8     9   (row 2 has row 0's name)


def test_keeps_the_order_and_skips_repeated_names():
    pool = make_pool([
        (0, 3, 6),   # kept
        (1, 3, 7),   # skipped: bottom b0 already used
        (2, 4, 8),   # skipped: top "T0 " is the same name as t0
        (1, 4, 8),   # kept
        (1, 5, 9),   # skipped: t1 already used
    ])
    kept, examined = select_top_k([0, 1, 2, 3, 4], pool, NAMES, k=5)
    assert kept == [0, 3] and examined == 5


def test_stops_at_k_and_reports_depth():
    pool = make_pool([(0, 3, 6), (1, 4, 7), (1, 5, 8)])
    assert select_top_k([0, 1, 2], pool, NAMES, k=2) == ([0, 1], 2)


def test_never_reorders_the_candidates():
    pool = make_pool([(0, 3, 6), (1, 4, 7)])
    assert select_top_k([1, 0], pool, NAMES, k=2)[0] == [1, 0]
    assert select_top_k([0, 1], pool, NAMES, k=2)[0] == [0, 1]


def test_rejects_an_outfit_with_a_repeated_name_inside_it():
    names = names_of(["same", "other", "same"])
    pool = make_pool([(0, 1, 2)])
    assert select_top_k([0], pool, names, k=5) == ([], 1)


def test_returns_a_short_list_instead_of_relaxing_the_rule():
    pool = make_pool([(0, 3, 6), (0, 4, 7), (0, 5, 8)])
    kept, examined = select_top_k([0, 1, 2], pool, NAMES, k=5)
    assert kept == [0] and examined == 3


def test_selection_reads_no_score():
    params = list(inspect.signature(select_top_k).parameters)
    assert params == ["order", "pool", "names", "k"]
    source = inspect.getsource(select_top_k)
    assert "score" not in source.split('"""')[2]          # code after the docstring


def test_same_input_same_output():
    pool = make_pool([(0, 3, 6), (1, 4, 7), (1, 5, 8), (2, 5, 9)])
    order = [3, 2, 1, 0]
    assert select_top_k(order, pool, NAMES) == select_top_k(order, pool, NAMES)


# ---------- real pool ----------

@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available")
def test_real_r0_selection_has_five_outfits_without_repeats():
    cat = pd.read_csv(CATALOGUE)
    names = normalise_names(cat)
    brief = load_briefs(ROOT / "configs" / "briefs_dev.json")[3]          # D04, the tightest pool
    pool = sample_candidate_pool(cat, brief, n=5000)
    kept, examined = select_top_k(r0_order(pool, brief.brief_id), pool, names, k=5)
    assert len(kept) == 5 and examined >= 5
    rows = pool.loc[kept, list(brief.slots)].to_numpy().ravel()
    assert len(set(names.loc[rows])) == len(rows)
