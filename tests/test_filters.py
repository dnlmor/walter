import pandas as pd

from src.recommendation.filters import Brief, candidate_pool, feasible_pools

COLUMNS = ["id", "productDisplayName", "gender", "slot", "baseColour", "articleType", "price"]


def make_catalogue(rows):
    return pd.DataFrame(rows, columns=COLUMNS)


def test_gender_keeps_own_gender_and_unisex():
    cat = make_catalogue([
        (1, "Men Shirt", "Men", "top", "Blue", "Shirts", 100.0),
        (2, "Women Top", "Women", "top", "Blue", "Tops", 100.0),
        (3, "Unisex Tee", "Unisex", "top", "Blue", "Tshirts", 100.0),
    ])
    assert set(candidate_pool(cat, Brief(gender="Men"), "top")["id"]) == {1, 3}
    assert set(candidate_pool(cat, Brief(gender="Women"), "top")["id"]) == {2, 3}


def test_only_the_requested_slot_is_returned():
    cat = make_catalogue([
        (1, "Shirt", "Men", "top", "Blue", "Shirts", 100.0),
        (2, "Jeans", "Men", "bottom", "Blue", "Jeans", 100.0),
    ])
    assert set(candidate_pool(cat, Brief(gender="Men"), "bottom")["id"]) == {2}


def test_kids_markers_are_excluded_but_girl_and_boy_are_not():
    cat = make_catalogue([
        (1, "ADIDAS Kids Unisex Uraha Grey Sports Shoes", "Unisex", "shoes", "Grey", "Sports Shoes", 100.0),
        (2, "Tantra Kid's Men Kya Boss Orange Kidswear", "Men", "shoes", "Orange", "Casual Shoes", 100.0),
        (3, "Artengo 452c Boy Kd White", "Unisex", "shoes", "White", "Sports Shoes", 100.0),
        (4, "Guess Women Party Girl White Watch", "Women", "shoes", "White", "Watches", 100.0),
        (5, "Plain Men Shoes", "Men", "shoes", "Black", "Casual Shoes", 100.0),
    ])
    assert set(candidate_pool(cat, Brief(gender="Men"), "shoes")["id"]) == {5}
    assert set(candidate_pool(cat, Brief(gender="Women"), "shoes")["id"]) == {4}


def test_colour_and_article_type_exclusions():
    cat = make_catalogue([
        (1, "Blue Shirt", "Men", "top", "Blue", "Shirts", 100.0),
        (2, "Red Shirt", "Men", "top", "Red", "Shirts", 100.0),
        (3, "Blue Tee", "Men", "top", "Blue", "Tshirts", 100.0),
    ])
    assert set(candidate_pool(cat, Brief("Men", exclude_colours=("Red",)), "top")["id"]) == {1, 3}
    assert set(candidate_pool(cat, Brief("Men", exclude_article_types=("Tshirts",)), "top")["id"]) == {1, 2}


def test_budget_prunes_products_that_cannot_be_part_of_an_affordable_outfit():
    cat = make_catalogue([
        (1, "Cheap Top", "Men", "top", "Blue", "Shirts", 200.0),
        (2, "Costly Top", "Men", "top", "Blue", "Shirts", 600.0),
        (3, "Jeans", "Men", "bottom", "Blue", "Jeans", 300.0),
        (4, "Shoes", "Men", "shoes", "Black", "Casual Shoes", 400.0),
    ])
    pools = feasible_pools(cat, Brief("Men", budget=1000.0))
    assert set(pools["top"]["id"]) == {1}      # 600 + 300 + 400 = 1300 > 1000
    assert set(pools["bottom"]["id"]) == {3}
    assert set(pools["shoes"]["id"]) == {4}


def test_every_pool_is_empty_when_even_the_cheapest_outfit_is_too_expensive():
    cat = make_catalogue([
        (1, "Top", "Men", "top", "Blue", "Shirts", 200.0),
        (2, "Jeans", "Men", "bottom", "Blue", "Jeans", 300.0),
        (3, "Shoes", "Men", "shoes", "Black", "Casual Shoes", 400.0),
    ])
    pools = feasible_pools(cat, Brief("Men", budget=800.0))
    assert all(len(pool) == 0 for pool in pools.values())


def test_an_empty_slot_makes_the_brief_infeasible():
    cat = make_catalogue([
        (1, "Top", "Men", "top", "Blue", "Shirts", 200.0),
        (2, "Jeans", "Men", "bottom", "Blue", "Jeans", 300.0),
    ])
    pools = feasible_pools(cat, Brief("Men", budget=5000.0))
    assert all(len(pool) == 0 for pool in pools.values())