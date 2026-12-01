import math

import numpy as np
import pandas as pd
import pytest

from src.evaluation.metrics import (dcg, distinct_item_share, mean_outfit_distance, ndcg_at_k,
                                    paired_bootstrap, per_brief_scores, precision_at_k)
from src.evaluation.rating import build_rating_sheet, collect_ratings, outfit_key


# ---------- metrics ----------

def test_precision_counts_missing_positions_as_not_relevant():
    assert precision_at_k([2, 1, 2, 0, 2], k=5) == 0.6
    assert precision_at_k([2, 2], k=5) == 0.4
    assert precision_at_k([2, 1, 0], k=5, relevant_min=1) == 0.4


def test_dcg_by_hand():
    assert math.isclose(dcg([2, 1]), 2 / math.log2(2) + 1 / math.log2(3))


def test_ndcg_uses_the_pool_as_ideal():
    pool = [2, 2, 2, 1, 1, 0]
    assert ndcg_at_k([2, 2, 2, 1, 1], pool) == pytest.approx(1.0)
    # five mediocre outfits are NOT perfect when better ones exist in the pool
    assert ndcg_at_k([1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 2, 2]) < 1.0
    assert math.isnan(ndcg_at_k([0, 0], [0, 0, 0]))
    assert ndcg_at_k([], [2, 1]) == 0.0


def test_per_brief_scores_gives_zero_to_a_brief_with_no_output():
    scores = per_brief_scores({"A": {"T01": [2, 2]}, "B": {}}, {"T01": [2, 2, 1]}, k=5)
    row_b = scores[scores["config"] == "B"].iloc[0]
    assert row_b["n_returned"] == 0 and row_b["P@5"] == 0 and row_b["NDCG@5"] == 0


def test_paired_bootstrap_detects_a_clear_difference_and_drops_nans():
    a = np.array([0.8, 0.6, 0.9, 0.7, np.nan] * 4)
    b = a - 0.2
    b[0] = np.nan
    out = paired_bootstrap(a, b, n_boot=2000, seed=1)
    assert out["mean_diff"] == pytest.approx(0.2)
    assert out["ci_low"] == pytest.approx(0.2) and out["ci_high"] == pytest.approx(0.2)
    assert out["n_dropped"] == 5 and out["n_briefs"] == 15


def test_paired_bootstrap_interval_covers_zero_for_noise():
    rng = np.random.default_rng(0)
    a, b = rng.random(20), rng.random(20)
    out = paired_bootstrap(a, a.copy(), n_boot=1000)
    assert out["mean_diff"] == 0 and out["ci_low"] == 0 and out["ci_high"] == 0
    out = paired_bootstrap(a, b, n_boot=1000)
    assert out["ci_low"] < out["mean_diff"] < out["ci_high"]


def test_diversity_measures():
    assert distinct_item_share([(1, 2, 3), (1, 4, 5)]) == 5 / 6
    emb = np.eye(4)
    row_of = {10: 0, 11: 1, 12: 2, 13: 3}
    assert mean_outfit_distance([(10,), (10,)], row_of, emb) == pytest.approx(0.0)
    assert mean_outfit_distance([(10,), (11,)], row_of, emb) == pytest.approx(1.0)
    assert math.isnan(mean_outfit_distance([(10,)], row_of, emb))


# ---------- pooling and blinding ----------

RESULTS = {
    "MV": {"T01": [(1, 2, 3), (4, 5, 6)], "T02": [(7, 8, 9)]},
    "M":  {"T01": [(3, 2, 1), (10, 11, 12)], "T02": [(7, 8, 13)]},   # (3,2,1) is MV's first outfit
}


def test_outfit_key_ignores_order():
    assert outfit_key([3, 1, 2]) == outfit_key((1, 2, 3)) == "1;2;3"


def test_sheet_is_pooled_deduplicated_and_blind():
    sheet, key, repeats = build_rating_sheet(RESULTS, repeat_share=0.0, seed=0)
    assert len(sheet) == 5                                   # 6 outfits, one shared
    assert "config" not in sheet.columns and "rank" not in sheet.columns
    assert len(key) == 6 and key["rating_id"].notna().all()
    shared = key[key["outfit"] == "1;2;3"]
    assert set(shared["config"]) == {"MV", "M"} and shared["rating_id"].nunique() == 1
    assert len(repeats) == 0


def test_repeats_point_to_an_original_of_the_same_outfit():
    sheet, key, repeats = build_rating_sheet(RESULTS, repeat_share=0.4, seed=3)
    assert len(repeats) == 2 and len(sheet) == 7
    s = sheet.set_index("rating_id")
    for rid, orig in zip(repeats["rating_id"], repeats["repeat_of"]):
        assert s.loc[rid, "outfit"] == s.loc[orig, "outfit"] and rid != orig
        assert rid not in set(key["rating_id"])


def test_shuffle_is_reproducible():
    a = build_rating_sheet(RESULTS, seed=7)[0]
    b = build_rating_sheet(RESULTS, seed=7)[0]
    pd.testing.assert_frame_equal(a, b)


def test_collect_ratings_rebuilds_ranked_lists():
    sheet, key, repeats = build_rating_sheet(RESULTS, repeat_share=0.4, seed=3)
    given = {"1;2;3": 2, "4;5;6": 0, "10;11;12": 1, "7;8;9": 2, "7;8;13": 1}
    sheet["rating"] = sheet["outfit"].map(given).astype("Int64")
    by_config, pool, consistency = collect_ratings(sheet, key, repeats)
    assert by_config["MV"]["T01"] == [2, 0] and by_config["M"]["T01"] == [2, 1]
    assert by_config["MV"]["T02"] == [2] and by_config["M"]["T02"] == [1]
    assert sorted(pool["T01"]) == [0, 1, 2]                 # the shared outfit counts once
    assert (consistency["first_rating"] == consistency["second_rating"]).all()


def test_collect_ratings_rejects_missing_or_invalid_ratings():
    sheet, key, repeats = build_rating_sheet(RESULTS, repeat_share=0.0)
    with pytest.raises(ValueError):
        collect_ratings(sheet, key, repeats)
    sheet["rating"] = pd.array([2, 1, 0, 3, 1], dtype="Int64")
    with pytest.raises(ValueError):
        collect_ratings(sheet, key, repeats)
