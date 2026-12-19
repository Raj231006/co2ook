import sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import core  # noqa: E402
CLEAN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../deliverable1/data/clean")
OUT = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)
DIM, MIN_RECIPES_EMB, MIN_RECIPES_CAND, SEED = 200, 10, 15, 0
SV_POWER, CTX_SMOOTH = 0.5, 0.75    # chosen on a small gold set of culinary swaps (scripts/tune.py)
ont = pd.read_csv(CLEAN / "ontology.csv")
ont = ont.rename(columns={"factor_kg_co2e_per_kg": "factor"})
ont["sub_class"] = [core.FUNCTIONAL_CLASS.get((g, c)) for g, c in zip(ont.group, ont.category)]
print("reading linked lines (densities and piece weights) ...")
ll = pd.read_csv(CLEAN / "lines_linked.csv", usecols=["qty", "unit", "ingredient", "grams", "grams_how"])
ll = ll[ll.grams.notna() & ll.qty.notna() & (ll.qty > 0)]
vol = ll[ll.grams_how.str.startswith("volume_x_density") & ll.unit.isin(core.VOLUME_ML)].copy()
vol["density"] = vol.grams / (vol.qty * vol.unit.map(core.VOLUME_ML))
vol = vol[(vol.density > 0.05) & (vol.density < 3)]
dens = vol.groupby("ingredient").density.agg(["median", "size"])
dens = dens[dens["size"] >= 3]["median"].rename("density_g_ml")
pc = ll[ll.grams_how.str.startswith("piece_weight") & (ll.unit.isna() | ll.unit.isin(["medium", "piece", "pieces"]))].copy()
pc["piece"] = pc.grams / pc.qty
piece = pc.groupby("ingredient").piece.agg(["median", "size"])
piece = piece[piece["size"] >= 3]["median"].rename("piece_g")
ont = ont.merge(dens, left_on="ingredient", right_index=True, how="left").merge(piece, left_on="ingredient", right_index=True, how="left")
ont["processed"] = ont.ingredient.map(lambda s: bool(core.PROCESSED.search(s)))
ont["candidate_ok"] = (ont.factor.notna() & ont.sub_class.notna() & ~ont.processed & (ont.n_recipes >= MIN_RECIPES_CAND)
                       & ont.match_type.isin(["exact", "keyword", "proxy", "fuzzy"]))
ont[["ingredient", "n_recipes", "group", "category", "sub_class", "match_type", "factor", "density_g_ml", "piece_g",
     "processed", "candidate_ok"]].round(4).to_csv(OUT / "ingredients.csv", index=False)
print(f"ingredients.csv: {len(ont)} rows, {ont.candidate_ok.sum()} candidate substitutes")
rec = pd.read_csv(CLEAN / "recipes_clean.csv", usecols=["ingredients"])
recipes = [sorted(set(str(x).split(";"))) for x in rec.ingredients]
cnt = {}
for r in recipes:
    for i in r:
        cnt[i] = cnt.get(i, 0) + 1
vocab = sorted(i for i, c in cnt.items() if c >= MIN_RECIPES_EMB)
ix = {v: k for k, v in enumerate(vocab)}
n = len(vocab)
rows, cols = [], []
for r in recipes:
    ids = [ix[i] for i in r if i in ix]
    for a in ids:
        for b in ids:
            if a != b:
                rows.append(a)
                cols.append(b)
C = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n)).tocsr().tocoo()
tot = C.data.sum()
row_p = np.asarray(sp.csr_matrix(C).sum(1)).ravel() / tot
ctx = np.asarray(sp.csr_matrix(C).sum(1)).ravel() ** CTX_SMOOTH      
ctx = ctx / ctx.sum()
pmi = np.log((C.data / tot) / (row_p[C.row] * ctx[C.col]))
keep = pmi > 0
P = sp.coo_matrix((pmi[keep], (C.row[keep], C.col[keep])), shape=(n, n)).tocsr()
rng = np.random.default_rng(SEED)
U, S, _ = svds(P, k=DIM, v0=rng.standard_normal(n))
o = np.argsort(-S)
E = U[:, o] * S[o] ** SV_POWER
E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
np.savez_compressed(OUT / "embeddings.npz", vocab=np.array(vocab), vectors=E.astype(np.float16))
print(f"embeddings: {n} ingredients x {E.shape[1]} dims")
store = core.Store(OUT)
common = [i for i in store.ing.index if i in store.vidx and pd.notna(store.ing.at[i, "factor"])
          and store.ing.at[i, "n_recipes"] >= MIN_RECIPES_CAND]
sim_rows, valid_rows = [], []
for name in common:
    o = store.ing.loc[name]
    nb = core.raw_neighbours(store, name, k=20)
    for rank, r in enumerate(nb.itertuples(), 1):
        sim_rows.append({"ingredient": name, "rank": rank, "candidate": r.substitute, "similarity": round(r.similarity, 4),
                         "ingredient_class": o["sub_class"], "candidate_class": r.sub_class,
                         "same_class": bool(r.sub_class == o["sub_class"]) if pd.notna(r.sub_class) else False,
                         "ingredient_factor": o["factor"], "candidate_factor": r.factor,
                         "lower_emission": bool(pd.notna(r.factor) and r.factor < o["factor"])})
    for rank, r in enumerate(core.suggest(store, name, top=10).itertuples(), 1):
        valid_rows.append({"ingredient": name, "rank": rank, "substitute": r.substitute, "similarity": round(r.similarity, 4),
                           "class": o["sub_class"], "ingredient_category": o["category"], "substitute_category": r.category,
                           "ingredient_factor": o["factor"], "substitute_factor": r.factor,
                           "kg_co2e_saved_per_kg": round(r.factor_saving, 3)})
pd.DataFrame(sim_rows).to_csv(OUT / "similarity_table.csv", index=False)
pd.DataFrame(valid_rows).to_csv(OUT / "valid_substitutes.csv", index=False)
print(f"similarity_table.csv: {len(sim_rows)} rows;  valid_substitutes.csv: {len(valid_rows)} rows for "
      f"{len({r['ingredient'] for r in valid_rows})} of {len(common)} common ingredients")
