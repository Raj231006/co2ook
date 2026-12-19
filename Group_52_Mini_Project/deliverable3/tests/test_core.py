import sys
from pathlib import Path
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core

@pytest.fixture(scope="module")
def store():
    return core.Store()

def test_formula():
    assert core.co2_saved(500, 99.48, 1.79) == pytest.approx(0.5 * (99.48 - 1.79))

def test_parse_lines():
    p = core.parse_line("1/2 cup milk"); assert (p["qty"], p["unit"], p["text"]) == (0.5, "cup", "milk")
    p = core.parse_line("2 (14 ounce) cans tomatoes"); assert p["inner_g"] == pytest.approx(14 * 28.35)
    assert core.parse_line("salt to taste")["qty"] is None

def test_resolve(store):
    assert store.resolve("boneless skinless chicken breasts, diced") == "chicken breast"
    assert store.resolve("Tomatoes") == "tomato"
    assert store.resolve("peanut butter") == "peanut butter"
    assert store.resolve("qqqzzz") is None

def test_recipe_footprint(store):
    df = core.parse_recipe("500 g ground beef\n1 kg potatoes", store)
    assert df.loc[0, "kg_co2e"] == pytest.approx(0.5 * 99.48, rel=1e-3)
    assert df.grams.tolist()[1] == pytest.approx(1000)

def test_unknown_lines_are_flagged_not_dropped(store):
    df = core.parse_recipe("2 cups xyzzy\nsalt\n3 cloves garlic", store)
    assert len(df) == 3 and (df.status != "ok").sum() >= 2

def test_every_valid_swap_obeys_both_filters(store):
    import pandas as pd
    v = pd.read_csv(core.DATA / "valid_substitutes.csv")
    assert len(v) > 1000
    assert (v.substitute_factor < v.ingredient_factor).all()
    assert (v.ingredient_factor - v.substitute_factor >= core.MIN_ABS_REDUCTION - 1e-9).all()
    cls = store.ing["sub_class"]
    assert (v.ingredient.map(cls) == v.substitute.map(cls)).all()
    assert not v.substitute.map(lambda s: bool(core.PROCESSED.search(s))).any()

def test_headline_examples(store):
    assert "soymilk" in set(core.suggest(store, "milk", top=5).substitute)
    names = set(core.suggest(store, "ground beef", top=5).substitute)
    assert names & {"kidney bean", "ground turkey"}
    assert core.suggest(store, "cheddar cheese").empty          # no lower-carbon cheese-like food in the ontology

def test_saving_matches_formula(store):
    s = core.suggest(store, "ground beef", grams=300, top=3)
    for r in s.itertuples():
        assert r.co2e_saved_kg == pytest.approx(0.3 * (99.48 - r.factor))

def test_plan_totals(store):
    df = core.parse_recipe("500 g ground beef\n2 cups milk\n1 onion", store)
    plan = core.swap_plan(store, df)
    assert set(plan.ingredient) == {"ground beef", "milk"}
    assert (plan.kg_co2e_saved > 0).all() and (plan.kg_co2e_saved <= plan.kg_co2e_before).all()
