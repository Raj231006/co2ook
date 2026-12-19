import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import core
from gold_swaps import GOLD, HELDOUT
CLEAN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../deliverable1/data/clean")
OUT = ROOT / "eval"; OUT.mkdir(exist_ok=True)
store = core.Store(); res = {}
sim = pd.read_csv(ROOT / "data/similarity_table.csv")
s = sim[sim.ingredient_class.notna() & sim.candidate_class.notna()].copy()
top10 = s[s["rank"] <= 10]
ing = store.ing
grp = dict(zip(ing.index, ing.group)); cat = dict(zip(ing.index, ing.category))
top10 = top10.assign(same_group=[grp[a] == grp[b] for a, b in zip(top10.ingredient, top10.candidate)],
                     same_category=[cat[a] == cat[b] for a, b in zip(top10.ingredient, top10.candidate)])
pool = ing[ing.factor.notna() & ing.sub_class.notna() & (ing.n_recipes >= 15)]
share = pool.sub_class.value_counts(normalize=True)
chance_class = float(np.mean([share[c] for c in top10.drop_duplicates("ingredient").ingredient.map(pool.sub_class.to_dict()).dropna()]))
res["A_same_class"] = {"ingredients": int(top10.ingredient.nunique()),
    "top10_same_functional_class": round(float(top10.same_class.mean()), 3),
    "top10_same_ontology_group": round(float(top10.same_group.mean()), 3),
    "top10_same_ontology_category": round(float(top10.same_category.mean()), 3),
    "chance_same_class_random_ingredient": round(chance_class, 3),
    "top1_same_functional_class": round(float(top10[top10["rank"] == 1].same_class.mean()), 3),
    "after_filter_same_class": 1.0}
by_class = top10.groupby("ingredient_class").same_class.agg(["mean", "size"]).round(3).sort_values("size", ascending=False)
by_class.to_csv(OUT / "same_class_by_class.csv")
valid = pd.read_csv(ROOT / "data/valid_substitutes.csv")
common = s.ingredient.unique()
has = set(valid.ingredient)
cand = store.cand
def possible(n):
    o = ing.loc[n]
    return bool(((cand.sub_class == o.sub_class) & (cand.factor <= min((1 - core.MIN_REDUCTION) * o.factor, o.factor - core.MIN_ABS_REDUCTION))).any()) and not core.PROCESSED.search(n)
poss = [n for n in common if possible(n)]
res["B_coverage"] = {"common_ingredients_with_class": len(common), "with_a_lower_carbon_candidate_in_class": len(poss),
                     "with_at_least_one_valid_suggestion": int(sum(n in has for n in poss)),
                     "share": round(sum(n in has for n in poss) / len(poss), 3),
                     "mean_valid_substitutes_per_ingredient_top10": round(float(valid.groupby("ingredient").size().mean()), 2)}
res["C_per_kg"] = {"mean_kg_co2e_saved_per_kg_top1": round(float(valid[valid["rank"] == 1]["kg_co2e_saved_per_kg"].mean()), 2),
                   "median_top1": round(float(valid[valid["rank"] == 1]["kg_co2e_saved_per_kg"].median()), 2),
                   "mean_all_suggestions": round(float(valid.kg_co2e_saved_per_kg.mean()), 2)}
ll = pd.read_csv(CLEAN / "lines_linked.csv", usecols=["id", "ingredient", "grams", "kg_co2e"]).dropna(subset=["grams"])
top1 = valid[valid["rank"] == 1].set_index("ingredient")
rec_tot = pd.read_csv(CLEAN / "recipes_clean.csv", usecols=["id", "footprint_kg"]).set_index("id").footprint_kg
rec_tot = rec_tot[rec_tot > 0]
ll = ll[ll.ingredient.isin(top1.index) & ll.id.isin(rec_tot.index)].copy()          # only recipes kept in Deliverable 1
ll["saved"] = ll.grams / 1000 * ll.ingredient.map(top1.kg_co2e_saved_per_kg)
by_rec = ll.groupby("id").saved.sum()
big = ll.loc[ll.groupby("id").saved.idxmax()].set_index("id").saved          # the single largest swap per recipe
tot = rec_tot.reindex(by_rec.index)
res["C_in_recipes"] = {"recipes_total": int(len(rec_tot)), "recipes_with_a_swap": int(len(by_rec)),
    "swap_lines": int(len(ll)),
    "mean_saved_per_swap_kg": round(float(ll.saved.mean()), 3), "median_saved_per_swap_kg": round(float(ll.saved.median()), 3),
    "mean_saved_per_swap_kg_for_lines_over_50g": round(float(ll[ll.grams > 50].saved.mean()), 3),
    "single_best_swap_mean_kg": round(float(big.mean()), 3), "single_best_swap_mean_pct": round(float((big / tot).mean() * 100), 1),
    "single_best_swap_median_pct": round(float((big / tot).median() * 100), 1),
    "all_top1_swaps_mean_kg": round(float(by_rec.mean()), 3), "all_top1_swaps_mean_pct": round(float((by_rec / tot).mean() * 100), 1),
    "all_top1_swaps_median_pct": round(float((by_rec / tot).median() * 100), 1),
    "mean_recipe_footprint_kg_of_those_recipes": round(float(tot.mean()), 2)}
def gold_eval(G, name):
    rng = np.random.default_rng(0); rows = []
    for o, acc in G.items():
        if o not in store.vidx or o not in store.ing.index:
            rows.append({"ingredient": o, "note": "not in vocabulary"}); continue
        full = core.suggest(store, o, top=200, max_per_category=200, min_sim=-1)
        top = list(core.suggest(store, o, top=5).substitute)
        pool_names = list(full.substitute)
        rnd5 = float(np.mean([any(a in rng.choice(pool_names, min(5, len(pool_names)), replace=False) for a in acc) for _ in range(300)])) if pool_names else 0.0
        rows.append({"ingredient": o, "hit@1": bool(top and top[0] in acc), "hit@5": any(a in top for a in acc),
                     "precision@5": float(np.mean([t in acc for t in top])) if top else 0.0, "random_hit@5": rnd5,
                     "n_valid_candidates": len(pool_names), "top5": "; ".join(top)})
    g = pd.DataFrame(rows); g.to_csv(OUT / f"{name}_results.csv", index=False)
    gv = g[g["hit@5"].notna()]
    return {"pairs": int(len(gv)), "not_in_vocabulary": int(g["hit@5"].isna().sum()), "hit@1": round(float(gv["hit@1"].astype(float).mean()), 3),
            "hit@5": round(float(gv["hit@5"].astype(float).mean()), 3), "precision@5": round(float(gv["precision@5"].mean()), 3),
            "random_hit@5": round(float(gv["random_hit@5"].mean()), 3)}
res["D_gold_tuning_set"] = gold_eval(GOLD, "gold")
res["D_gold_tuning_set"]["note"] = "also used to choose the embedding settings, so optimistic"
res["D_heldout"] = gold_eval(HELDOUT, "heldout")
freq = ing[(ing.index.isin(has)) & ing.n_recipes.notna()].sort_values("n_recipes", ascending=False).head(60)
rows = []
for n in freq.index:
    d = core.suggest(store, n, top=3)
    rows.append({"ingredient": n, "n_recipes": int(freq.at[n, "n_recipes"]), "factor": freq.at[n, "factor"],
                 "top3": "; ".join(f"{r.substitute} ({r.factor:.2f}, sim {r.similarity:.2f})" for r in d.itertuples())})
pd.DataFrame(rows).to_csv(OUT / "review_sample.csv", index=False)
json.dump(res, open(OUT / "results.json", "w"), indent=2)
print(json.dumps(res, indent=2)); print(by_class.to_string())
