import copy
import inspect

import numpy as np
import pandas as pd
import pytest

from src.compatibility.rules import ColourRules, FormalityRules
from src.recommendation import scoring
from src.recommendation.scoring import (build_query, combine, image_component, load_scoring_config,
                                        metadata_components, occasion_fit, pair_component, percentile,
                                        slot_image_percentiles, validate_scoring_config)


@pytest.fixture(scope="module")
def cfg():
    return load_scoring_config()


@pytest.fixture(scope="module")
def colour_rules():
    return ColourRules.from_json()


@pytest.fixture(scope="module")
def formality_rules():
    return FormalityRules.from_json()


# ---------- percentiles ----------

def test_percentile_direction_and_ties():
    p = percentile([0.1, 0.5, 0.5, 0.9])
    assert p.tolist() == pytest.approx([0.0, 0.5, 0.5, 1.0])


@pytest.mark.parametrize("scores", [[3.0], [2.0, 2.0, 2.0, 2.0]])
def test_single_candidate_and_all_tied_give_half(scores):
    assert (percentile(scores) == 0.5).all()


def test_percentile_keeps_the_index_and_ignores_order():
    s = pd.Series([5.0, 1.0, 5.0], index=[30, 10, 20])
    p = percentile(s)
    assert p.loc[30] == p.loc[20] == 0.75 and p.loc[10] == 0.0
    assert percentile(s.iloc[::-1]).loc[30] == 0.75


def test_percentile_refuses_nan():
    with pytest.raises(ValueError):
        percentile([0.1, np.nan])


# ---------- occasion fit ----------

def items_frame(rows, article="Tshirts"):
    frame = pd.DataFrame(rows, columns=["usage", "attr_occasion", "formality_final"])
    return frame.assign(articleType=article)


def test_explicit_labels_give_one_and_record_their_source(cfg):
    items = items_frame([
        ("Formal", None, 4),        # usage match
        ("Casual", "Work", 2),      # Occasion attribute match, labels disagree
        ("Formal", "Formal", 4),    # both
        ("Casual", None, 2),        # no label: formality distance |2 - 4| / 3
    ])
    out = occasion_fit(items, "office", cfg)
    assert out["fit"].tolist() == pytest.approx([1.0, 1.0, 1.0, 1 - 2 / 3])
    assert out["match_source"].tolist() == ["usage", "occasion_attr", "both", "formality_distance"]
    assert out["labels_disagree"].tolist() == [False, True, False, False]


def test_missing_or_unknown_labels_fall_back_to_formality(cfg):
    items = items_frame([(None, None, 1), ("Ethnic", None, 2), ("Travel", "Maternity", 3)])
    out = occasion_fit(items, "sports", cfg)
    assert out["fit"].tolist() == pytest.approx([1.0, 1 - 1 / 3, 1 - 2 / 3])
    assert set(out["match_source"]) == {"formality_distance"}
    assert not out["labels_disagree"].any()


@pytest.mark.parametrize("occasion", ["office", "smart_casual", "party"])
def test_flip_flops_get_zero_for_restricted_occasions_whatever_the_labels(cfg, occasion):
    items = pd.DataFrame({"articleType": ["Flip Flops", "Flip Flops", "Casual Shoes"],
                          "usage": ["Casual", "Party", "Casual"], "attr_occasion": [None, "Party", None],
                          "formality_final": [2, 3, 2]})
    out = occasion_fit(items, occasion, cfg)
    assert out["fit"].iloc[0] == 0.0 and out["fit"].iloc[1] == 0.0      # even a Party label loses
    assert out["match_source"].iloc[:2].tolist() == ["occasion_restriction"] * 2
    assert out["fit"].iloc[2] > 0 and out["match_source"].iloc[2] != "occasion_restriction"


@pytest.mark.parametrize("occasion", ["casual", "sports"])
def test_flip_flops_are_not_restricted_for_other_occasions(cfg, occasion):
    items = pd.DataFrame({"articleType": ["Flip Flops"], "usage": ["Casual"], "attr_occasion": [None],
                          "formality_final": [2]})
    out = occasion_fit(items, occasion, cfg)
    assert out["fit"].iloc[0] > 0 and out["match_source"].iloc[0] != "occasion_restriction"


def test_only_flip_flops_are_restricted(cfg):
    for occ in cfg["occasions"].values():
        assert set(occ["excluded_article_types"]) <= {"Flip Flops"}


def test_restriction_list_must_be_a_list(cfg):
    broken = copy.deepcopy(cfg)
    broken["occasions"]["office"]["excluded_article_types"] = "Flip Flops"
    with pytest.raises(ValueError):
        validate_scoring_config(broken)


@pytest.mark.parametrize("occasion, target", [("sports", 1), ("casual", 2), ("smart_casual", 3), ("party", 3), ("office", 4)])
def test_targets_match_the_approved_table(cfg, occasion, target):
    assert cfg["occasions"][occasion]["target_formality"] == target


# ---------- metadata components ----------

@pytest.fixture
def toy():
    items = pd.DataFrame({
        "articleType": ["Casual Shoes", "Tshirts", "Jeans", "Shirts", "Trousers", "Flip Flops"],
        "baseColour": ["Black", "Red", "Green", "Blue", "Navy Blue", "Multi"],
        "usage": ["Casual", "Casual", "Sports", "Formal", "Formal", "Casual"],
        "attr_occasion": [None] * 6,
        "formality_final": [2, 2, 1, 4, 4, 2],
    }, index=[0, 1, 2, 3, 4, 5])
    outfits = pd.DataFrame({"top": [1, 3], "bottom": [2, 4], "shoes": [0, 5]})
    return items, outfits


def test_metadata_components_by_hand(cfg, colour_rules, formality_rules, toy):
    items, outfits = toy
    m = metadata_components(outfits, items, "casual", cfg, colour_rules, formality_rules)
    # outfit 0: Red top (Casual 1.0), Green bottom (Sports, level 1 -> 1 - 1/3), Black shoes (1.0)
    assert m.loc[0, "occasion"] == pytest.approx((1 + 2 / 3 + 1) / 3)
    assert m.loc[0, "colour"] == pytest.approx((0.25 + 1 + 1) / 3)       # Red-Green, Red-Black, Green-Black
    assert m.loc[0, "formality"] == pytest.approx(1 - (2 - 1) / 3)
    # outfit 1: Blue, Navy, Multi -> Multi makes two pairs unknown (0.5), Blue-Navy neutral (1.0)
    assert m.loc[1, "colour"] == pytest.approx((1 + 0.5 + 0.5) / 3)


def test_metadata_components_never_see_embeddings():
    params = inspect.signature(metadata_components).parameters
    assert not any("emb" in name or "image" in name or "query" in name for name in params)


# ---------- image component ----------

def test_query_is_unit_length_and_weighted(cfg):
    prompts = np.array([[1.0, 0, 0], [0, 2.0, 0]])
    brief = np.array([0, 0, 5.0])
    q = build_query(prompts, brief, cfg)
    assert np.linalg.norm(q) == pytest.approx(1.0)
    assert q[0] == pytest.approx(q[1]) and q[2] > 0
    assert np.linalg.norm(build_query(prompts, None, cfg)) == pytest.approx(1.0)


def test_slot_percentiles_are_computed_per_slot():
    emb = np.array([[1.0, 0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    q = np.array([1.0, 0.0])
    pct = slot_image_percentiles({"top": [0, 1], "shoes": [2, 3]}, emb, q)
    # shoes score far lower than tops in raw cosine, but the best shoe still gets 1.0 in its slot
    assert pct["top"].loc[0] == 1.0 and pct["shoes"].loc[3] == 1.0
    assert pct["top"].loc[1] == 0.0 and pct["shoes"].loc[2] == 0.0


def test_image_component_is_the_mean_over_slots_and_never_sees_metadata():
    pct = {"top": pd.Series([1.0, 0.0], index=[0, 1]), "shoes": pd.Series([0.5, 1.0], index=[2, 3])}
    outfits = pd.DataFrame({"top": [0, 1], "shoes": [3, 2]})
    assert image_component(outfits, pct).tolist() == pytest.approx([1.0, 0.25])
    params = inspect.signature(image_component).parameters
    assert list(params) == ["outfits", "slot_percentiles"]


def test_image_scores_do_not_change_when_metadata_is_shuffled(cfg, colour_rules, formality_rules, toy):
    items, outfits = toy
    pct = {s: pd.Series(np.linspace(0, 1, 6), index=range(6)) for s in outfits.columns}
    before = image_component(outfits, pct)
    shuffled = items.sample(frac=1, random_state=0).set_axis(items.index)
    metadata_components(outfits, shuffled, "casual", cfg, colour_rules, formality_rules)
    assert image_component(outfits, pct).equals(before)


# ---------- pair component ----------

def test_pair_component_averages_the_template_pairs(cfg):
    outfits = pd.DataFrame({"top": [0], "bottom": [1], "shoes": [2]})
    table = {(0, 1): 0.3, (0, 2): 0.6, (1, 2): 0.9}
    fn = lambda a, b: np.array([table[(x, y)] for x, y in zip(a, b)])
    assert pair_component(outfits, "top_bottom_shoes", cfg, fn).iloc[0] == pytest.approx(0.6)
    dress = pd.DataFrame({"one_piece": [7], "shoes": [8]})
    assert pair_component(dress, "one_piece_shoes", cfg, lambda a, b: np.array([0.42])).iloc[0] == 0.42


# ---------- combination ----------

@pytest.fixture
def components():
    return pd.DataFrame({
        "occasion":  [1.0, 0.5, 0.5, 0.0],
        "colour":    [1.0, 1.0, 0.25, 1.0],
        "formality": [1.0, 0.67, 1.0, 0.0],
        "image":     [0.1, 0.9, 0.5, 0.3],
        "P":         [0.0, 0.0, 0.0, 9.0],
    })


def test_each_configuration_uses_only_its_own_parts(cfg, components):
    m = combine(components, "M", cfg)
    v = combine(components, "V", cfg)
    changed = components.assign(image=components["image"][::-1].to_numpy())
    assert combine(changed, "M", cfg).equals(m)                    # M ignores the image
    meta_changed = components.assign(occasion=0.0, colour=0.0, formality=0.0)
    assert combine(meta_changed, "V", cfg).equals(v)               # V ignores metadata
    assert v.tolist() == pytest.approx(percentile(components["image"]).tolist())


def test_mv_and_mvp_are_weighted_percentiles(cfg, components):
    m, v = combine(components, "M", cfg), combine(components, "V", cfg)
    mv = combine(components, "MV", cfg)
    assert mv.tolist() == pytest.approx((0.5 * percentile(m) + 0.5 * percentile(v)).tolist())
    mvp = combine(components, "MV+P", cfg)
    assert mvp.tolist() == pytest.approx((0.9 * percentile(mv) + 0.1 * percentile(components["P"])).tolist())
    assert combine(components, "MV", cfg).between(0, 1).all()


def test_scores_depend_only_on_the_shared_candidate_set(cfg, components):
    # the same outfits in another order get the same scores
    shuffled = components.sample(frac=1, random_state=1)
    assert combine(shuffled, "MV", cfg).sort_index().equals(combine(components, "MV", cfg))


# ---------- config validation ----------

@pytest.mark.parametrize("break_it", [
    lambda c: c["weights"]["M"].update(occasion=0.6),               # sums to 1.1
    lambda c: c["weights"]["MV"].update(M=-0.5, V=1.5),
    lambda c: c["occasions"].pop("party"),
    lambda c: c["occasions"]["office"].update(target_formality=5),
    lambda c: c["occasions"]["casual"].update(prompts=[]),
    lambda c: c["pair_scorer"]["template_pairs"]["one_piece_shoes"].append(["top", "shoes"]),
])
def test_invalid_scoring_configs_are_rejected(cfg, break_it):
    broken = copy.deepcopy(cfg)
    break_it(broken)
    with pytest.raises(ValueError):
        validate_scoring_config(broken)


def test_scoring_module_does_not_import_torch():
    source = inspect.getsource(scoring)
    assert "import torch" not in source and "transformers" not in source
