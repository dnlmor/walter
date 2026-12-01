import inspect
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.compatibility.pair_scorer import NEUTRAL_MODEL, PairScorer, pair_features
from src.recommendation import outfits as outfits_module
from src.recommendation.briefs import Brief
from src.recommendation.outfits import (brief_seed, pool_report, random_baseline,
                                        sample_candidate_pool)
from src.recommendation.ranking import order_by_score, tied_with_kth

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "data" / "processed" / "catalogue_fpi.csv"


def toy_catalogue():
    rows = []
    for slot, prices in [("top", [100, 200, 300]), ("bottom", [100, 200, 300]), ("shoes", [100, 200, 300])]:
        for p in prices:
            rows.append({"productDisplayName": f"{slot} {p}", "gender": "Men", "slot": slot,
                         "baseColour": "Black", "articleType": "X", "price": float(p)})
    rows.append({"productDisplayName": "women top", "gender": "Women", "slot": "top",
                 "baseColour": "Black", "articleType": "X", "price": 50.0})
    return pd.DataFrame(rows)


# ---------- the shared pool ----------

def test_pool_is_exactly_the_feasible_set_when_n_equals_its_size():
    cat = toy_catalogue()
    brief = Brief("Men", budget=500, brief_id="toy")
    feasible = {
        (t, b, s)
        for t, b, s in product(range(0, 3), range(3, 6), range(6, 9))
        if cat.loc[[t, b, s], "price"].sum() <= 500
    }
    pool = sample_candidate_pool(cat, brief, n=len(feasible))
    assert set(map(tuple, pool[["top", "bottom", "shoes"]].to_numpy())) == feasible
    assert 9 not in set(pool["top"])                         # the women's top never appears


def test_pool_is_reproducible_and_brief_specific():
    cat = toy_catalogue()
    a = sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="A"), n=10)
    b = sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="A"), n=10)
    c = sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="B"), n=10)
    pd.testing.assert_frame_equal(a, b)
    assert not a[["top", "bottom", "shoes"]].equals(c[["top", "bottom", "shoes"]])
    assert brief_seed("A") == brief_seed("A") != brief_seed("B")


def test_pool_has_no_duplicates_and_a_valid_tiebreak():
    cat = toy_catalogue()
    pool = sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="A"), n=20)
    assert not pool.duplicated(["top", "bottom", "shoes"]).any()
    assert sorted(pool["tiebreak"]) == list(range(20))
    assert (pool["price"] <= 900).all()


def test_the_sampler_never_returns_fewer_than_requested():
    cat = toy_catalogue()
    with pytest.raises(ValueError):                          # 27 combinations < 30
        sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="A"), n=30)
    with pytest.raises(RuntimeError):                        # 8 combinations, only 4 fit 400
        sample_candidate_pool(cat, Brief("Men", budget=400, brief_id="A"), n=5, max_draws_factor=20)


def test_the_sampler_uses_no_score_and_no_embedding():
    params = list(inspect.signature(sample_candidate_pool).parameters)
    assert params == ["catalogue", "brief", "n", "base_seed", "max_draws_factor"]
    source = inspect.getsource(outfits_module)
    for forbidden in ["scoring", "pair_scorer", "embedding", "joblib", "clip"]:
        assert f"import {forbidden}" not in source and f"{forbidden} import" not in source


def test_r0_is_reproducible_and_draws_from_the_pool():
    cat = toy_catalogue()
    pool = sample_candidate_pool(cat, Brief("Men", budget=900, brief_id="A"), n=20)
    picks = random_baseline(pool, "A", k=5)
    assert picks == random_baseline(pool, "A", k=5)
    assert len(set(picks)) == 5 and set(picks) <= set(pool.index)


def test_pool_report():
    cat = toy_catalogue()
    brief = Brief("Men", budget=900, brief_id="A")
    report = pool_report(sample_candidate_pool(cat, brief, n=27), cat, brief)
    assert report["outfits"] == 27 and report["duplicate_outfits"] == 0
    assert report["top_unique"] == 3 and report["top_coverage"] == 1.0 and report["top_max_repeats"] == 9


@pytest.mark.skipif(not CATALOGUE.exists(), reason="catalogue not available")
def test_real_pool_respects_every_hard_filter():
    cat = pd.read_csv(CATALOGUE)
    brief = Brief("Women", budget=4000, exclude_article_types=("Heels",), brief_id="check")
    pool = sample_candidate_pool(cat, brief, n=2000)
    items = pd.concat([cat.loc[pool[s]] for s in brief.slots])
    assert items["gender"].isin(["Women", "Unisex"]).all()
    assert not items["articleType"].eq("Heels").any()
    assert (pool["price"] <= 4000).all() and len(pool) == 2000


# ---------- ranking with ties ----------

def test_order_by_score_breaks_ties_with_the_shared_tiebreak():
    scores = pd.Series([0.5, 0.9, 0.5, 0.1], index=[10, 11, 12, 13])
    tiebreak = pd.Series([3, 0, 1, 2], index=[10, 11, 12, 13])
    assert order_by_score(scores, tiebreak) == [11, 12, 10, 13]


def test_floating_point_noise_is_a_tie():
    scores = pd.Series([0.1 + 0.2, 0.3], index=[0, 1])      # 0.30000000000000004 vs 0.3
    assert order_by_score(scores, pd.Series([1, 0], index=[0, 1])) == [1, 0]
    assert order_by_score(scores, pd.Series([0, 1], index=[0, 1])) == [0, 1]


def test_ordering_is_reproducible_and_needs_unique_tiebreaks():
    scores = pd.Series(np.zeros(50))
    tb = pd.Series(np.random.default_rng(0).permutation(50))
    assert order_by_score(scores, tb) == order_by_score(scores, tb) == list(tb.sort_values().index)
    with pytest.raises(ValueError):
        order_by_score(scores, pd.Series(np.zeros(50)))


def test_tied_with_kth():
    assert tied_with_kth(pd.Series([1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.2]), k=5) == 6
    assert tied_with_kth(pd.Series([5.0, 4, 3, 2, 1, 0]), k=5) == 5


# ---------- pair scorer wrapper ----------

def fitted_toy_model(dim=4):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2 * dim))
    y = (X[:, 0] > 0).astype(int)
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.001)).fit(X, y)


def test_pair_scorer_matches_the_model_and_is_symmetric(tmp_path):
    emb = np.random.default_rng(1).normal(size=(6, 4))
    model = fitted_toy_model()
    path = tmp_path / "toy.joblib"
    import joblib
    joblib.dump(model, path)
    scorer = PairScorer.load(emb, path)
    a, b = np.array([0, 1, 2]), np.array([3, 4, 5])
    expected = model.decision_function(pair_features(emb[a], emb[b]))
    assert np.allclose(scorer(a, b), expected)
    assert np.allclose(scorer(a, b), scorer(b, a))


def test_pair_scorer_checks_the_embedding_size():
    with pytest.raises(ValueError):
        PairScorer(fitted_toy_model(dim=4), np.zeros((3, 5)))


@pytest.mark.skipif(not NEUTRAL_MODEL.exists(), reason="saved pair scorer not available")
def test_the_saved_neutral_model_loads_with_512_dim_embeddings():
    scorer = PairScorer.load(np.random.default_rng(0).normal(size=(4, 512)))
    assert scorer(np.array([0, 1]), np.array([2, 3])).shape == (2,)