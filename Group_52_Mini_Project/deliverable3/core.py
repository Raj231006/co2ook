from __future__ import annotations
import difflib
import re
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
_HERE = Path(__file__).resolve().parent
DATA = _HERE / "data" if (_HERE / "data" / "ingredients.csv").exists() else _HERE   # works with or without a data/ 
FUNCTIONAL_CLASS = {
    # Protein: meat, fish, eggs, pulses, tofu/tempeh
    ("Meat", "Beef"): "Protein", ("Meat", "Lamb & Mutton"): "Protein", ("Meat", "Pig Meat"): "Protein",
    ("Meat", "Pig Meat (lard proxy)"): "Protein", ("Meat", "Poultry Meat"): "Protein",
    ("Fish & seafood", "Fish"): "Protein", ("Fish & seafood", "Prawns"): "Protein",
    ("Dairy & eggs", "Eggs"): "Protein",
    ("Legumes & nuts", "Other Pulses"): "Protein",
    ("Legumes & nuts", "Tofu"): "Protein",
    # Milk-type dairy (cow's milk, cream, yogurt) and its plant alternatives (soy, almond, oat, coconut milk)
    ("Dairy & eggs", "Milk"): "Milk & plant milks", ("Dairy alternatives", "Soy milk"): "Milk & plant milks",
    # Cheese stands alone: the ontology has no lower-carbon cheese-like food
    ("Dairy & eggs", "Cheese"): "Cheese",
    # Cooking fats: butter, margarine, oils
    ("Dairy & eggs", "Butter"): "Fats & oils", ("Oils & fats", "Margarine"): "Fats & oils",
    ("Oils & fats", "Olive Oil"): "Fats & oils", ("Oils & fats", "Vegetable Oil"): "Fats & oils",
    ("Oils & fats", "Vegetable Oil (proxy)"): "Fats & oils",
    ("Legumes & nuts", "Nuts"): "Nuts & seeds", ("Legumes & nuts", "Groundnuts"): "Nuts & seeds",
    ("Sugar & sweeteners", "Sugar"): "Sugar & sweeteners", ("Sugar & sweeteners", "Chocolate"): "Chocolate & cocoa",
    ("Beverages", "Coffee"): "Coffee", ("Beverages", "Wine & alcohol"): "Wine & alcohol",
}
for _cat in ["Barley", "Maize", "Oats", "Other grains (wheat proxy)", "Rice", "Wheat"]:
    FUNCTIONAL_CLASS[("Grains & bakery", _cat)] = "Grains & bakery"
# fresh peas (snow pea, pea pod, green pea) are eaten as a vegetable, not as a protein swap
FUNCTIONAL_CLASS[("Legumes & nuts", "Peas")] = "Vegetables"
for _cat in ["Brassicas", "Cassava", "Onions & Leeks", "Other Vegetables", "Potatoes", "Root Vegetables", "Tomatoes"]:
    FUNCTIONAL_CLASS[("Vegetables", _cat)] = "Vegetables"
for _cat in ["Apples", "Bananas", "Berries & Grapes", "Citrus Fruit", "Other Fruit"]:
    FUNCTIONAL_CLASS[("Fruits", _cat)] = "Fruits"

# Deliverable 1 maps some prepared foods to a raw category by keyword (e.g. "beef broth" -> Beef,
# "hamburger bun" -> Beef, "cream of mushroom soup" -> Milk). These are not real swap targets, so we never
# offer a swap for them or to them.
PROCESSED = re.compile(
    r"\b(broth|stock|bouillon|consomme|soup|bun|buns|roll|rolls|cube|cubes|seasoning|sauce|gravy|juice|extract|"
    r"flavou?ring|mix|dressing|pie|cake|cookie|cookies|pudding|bread|breadcrumb|crumb|crumbs|cracker|jerky|"
    r"stuffing|frosting|syrup|liqueur|schnapps|vinegar|vinaigrette|mayonnaise|mayo|paste|substitute|simply|chip|chips|cornbread|zest)\b")

MAX_PER_CATEGORY = 3          # show at most this many substitutes from one ontology category (keeps the list varied)
MIN_REDUCTION = 0.15          # a swap must cut the emission factor by at least this share ...
MIN_ABS_REDUCTION = 0.25      # ... and by at least this many kg CO2e per kg (drops onion -> carrot style noise)
MIN_SIMILARITY = 0.05        
_SKIP_S = {"molasses", "hummus", "asparagus", "couscous", "swiss", "watercress", "grits", "cress", "lemongrass",
           "citrus", "bass", "gas"}
def _singular_word(w: str) -> str:
    if w in _SKIP_S or len(w) <= 3:
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith("oes"):
        return w[:-2]
    if w.endswith(("ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith(("ss", "us", "is")):
        return w
    return w[:-1] if w.endswith("s") else w

def singular(text: str) -> str:
    return " ".join(_singular_word(w) for w in text.split())


class Store: 
    def __init__(self, data_dir: Path = DATA):
        self.ing = pd.read_csv(data_dir / "ingredients.csv").set_index("ingredient", drop=False)
        z = np.load(data_dir / "embeddings.npz", allow_pickle=False)
        self.vocab = [str(v) for v in z["vocab"]]
        self.emb = z["vectors"].astype(np.float32)
        self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True) + 1e-9
        self.vidx = {v: i for i, v in enumerate(self.vocab)}
        self.names = set(self.ing.index)
        self.by_len = sorted(self.names, key=len, reverse=True)
        self._sing = {}
        for n in self.names:
            self._sing.setdefault(singular(n), n)
        # candidate pool: priced, common enough, in the embedding vocabulary, not a prepared item
        c = self.ing[self.ing.candidate_ok]
        self.cand = c[c.index.isin(self.vidx)]
        self.cand_idx = np.array([self.vidx[i] for i in self.cand.index])
        self.cand_sub_class = self.cand.sub_class.values
        self.cand_factor = self.cand.factor.values
        self.cand_category = self.cand.category.values
    def resolve(self, text: str):
       #Map free text such as 'boneless skinless chicken breasts, diced' to a known ingredient name (or None)
        t = re.sub(r"\([^)]*\)", " ", str(text).lower())
        t = re.sub(r"[^a-z\- ]", " ", t.split(",")[0] if re.search(r"[a-z]", t.split(",")[0]) else t)
        t = re.sub(r"\s+", " ", t).strip()
        if not t:
            return None
        if t in self.names:
            return t
        s = singular(t)
        if s in self._sing:
            return self._sing[s]
        words = s.split()
        best = None
        for n in range(len(words), 0, -1):
            hits = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
            hits = [self._sing[h] for h in hits if h in self._sing]
            if hits:
                best = max(hits, key=lambda h: self.ing.at[h, "n_recipes"])
                break
        if best:
            return best
        close = difflib.get_close_matches(s, list(self._sing), n=1, cutoff=0.88)
        return self._sing[close[0]] if close else None

    def search(self, q: str, limit: int = 15):
        q = q.strip().lower()
        hits = [n for n in self.names if q in n]
        return sorted(hits, key=lambda n: (not n.startswith(q), len(n), n))[:limit]
NUM = r"\d+\s\d+/\d+|\d+/\d+|\d+(?:\.\d+)?"
WEIGHT_G = {"g": 1, "gram": 1, "grams": 1, "kg": 1000, "kilogram": 1000, "kilograms": 1000,
            "oz": 28.35, "ounce": 28.35, "ounces": 28.35, "lb": 453.6, "lbs": 453.6, "pound": 453.6, "pounds": 453.6}
VOLUME_ML = {"cup": 236.6, "cups": 236.6, "c": 236.6, "tablespoon": 14.79, "tablespoons": 14.79, "tbsp": 14.79,
             "tbs": 14.79, "teaspoon": 4.93, "teaspoons": 4.93, "tsp": 4.93, "ml": 1, "l": 1000, "liter": 1000,
             "liters": 1000, "pint": 473, "pints": 473, "quart": 946, "quarts": 946, "gallon": 3785, "gallons": 3785,
             "fl_oz": 29.57}
SMALL_UNIT_G = {"pinch": 0.4, "dash": 0.6, "clove": 3, "cloves": 3, "stalk": 40, "stalks": 40, "slice": 25,
                "slices": 25, "sprig": 2, "sprigs": 2, "can": 400, "cans": 400, "package": 250, "packages": 250,
                "stick": 113, "sticks": 113, "drop": 0.05, "drops": 0.05, "inch": 6, "inches": 6, "bottle": 355,
                "bottles": 355, "pinches": 0.4, "dashes": 0.6}
SIZE_WORDS = {"small": 0.7, "medium": 1.0, "large": 1.3, "piece": 1.0, "pieces": 1.0}
HEAD_G = {"garlic": 40, "cabbage": 900, "cauliflower": 600, "lettuce": 500, "broccoli": 350, "celery": 500, "fennel": 250}
BUNCH_G = {"cilantro": 30, "coriander": 30, "parsley": 30, "basil": 25, "mint": 25, "dill": 25, "thyme": 10,
           "green onion": 100, "scallion": 100, "spinach": 300, "kale": 250, "radish": 150, "beet": 400,
           "carrot": 500, "asparagus": 450, "collard": 400, "chard": 300, "watercress": 100, "arugula": 100}
HEAD_BUNCH = {"head": HEAD_G, "heads": HEAD_G, "bunch": BUNCH_G, "bunches": BUNCH_G}
DEFAULT_PIECE_BY_GROUP = {"Vegetables": 100, "Fruits": 120, "Spices & minor": 3, "Meat": 150, "Fish & seafood": 150,
                          "Grains & bakery": 50, "Dairy & eggs": 100, "Legumes & nuts": 100}
ALL_UNITS = set(WEIGHT_G) | set(VOLUME_ML) | set(SMALL_UNIT_G) | set(SIZE_WORDS) | set(HEAD_BUNCH)
PAREN_UNITS = {"fluid ounce": 29.57, "fl oz": 29.57, "ounces": 28.35, "ounce": 28.35, "oz": 28.35, "grams": 1,
               "gram": 1, "g": 1, "pounds": 453.6, "pound": 453.6, "lb": 453.6, "ml": 1}
_PAREN_RE = "|".join(sorted(PAREN_UNITS, key=len, reverse=True))
def _to_num(text: str) -> float:
    return float(sum(Fraction(p) for p in text.strip().split()))
def parse_line(line: str) -> dict:
    s = re.sub(r"\s+", " ", str(line)).strip()
    s = re.sub(r"^[\-\*•]\s*", "", s)
    m = re.match(rf"^({NUM})(?:\s*-\s*({NUM}))?\s*(.*)$", s)
    if not m:
        return {"qty": None, "unit": None, "inner_g": None, "text": s}
    lo = _to_num(m.group(1))
    hi = _to_num(m.group(2)) if m.group(2) else lo
    rest, inner_g = m.group(3), None
    pm = re.match(rf"^\(({NUM})\s*({_PAREN_RE})\.?\)\s*(.*)$", rest, re.I)
    if pm:
        inner_g = _to_num(pm.group(1)) * PAREN_UNITS[pm.group(2).lower()]
        rest = pm.group(3)
    rest = re.sub(r"^fluid\s+(ounces?|oz)\b", "fl_oz", rest, flags=re.I)
    words = rest.split(" ")
    unit = None
    if words and words[0].lower().strip(",.") in ALL_UNITS:
        unit = words[0].lower().strip(",.")
        rest = " ".join(words[1:])
    if rest.lower().startswith("of "):
        rest = rest[3:]
    return {"qty": (lo + hi) / 2, "unit": unit, "inner_g": inner_g, "text": rest}
def to_grams(p: dict, name: str | None, ing_row) -> tuple[float | None, str]:
    q, u = p["qty"], p["unit"]
    if q is None:
        return None, "no quantity"
    if p["inner_g"] is not None:
        return q * p["inner_g"], "pack weight given"
    if u in WEIGHT_G:
        return q * WEIGHT_G[u], "weight"
    density = 1.0
    piece_g = None
    group = None
    if ing_row is not None:
        density = float(ing_row["density_g_ml"]) if pd.notna(ing_row["density_g_ml"]) else 1.0
        piece_g = float(ing_row["piece_g"]) if pd.notna(ing_row["piece_g"]) else None
        group = ing_row["group"]
    if u in VOLUME_ML:
        return q * VOLUME_ML[u] * density, "volume x density"
    if u in HEAD_BUNCH:
        for key in sorted(HEAD_BUNCH[u], key=len, reverse=True):
            if name and key in name:
                return q * HEAD_BUNCH[u][key], "typical head/bunch weight"
        return q * (400 if u.startswith("head") else 100), "typical head/bunch weight"
    if u in SMALL_UNIT_G:
        return q * SMALL_UNIT_G[u], "typical unit weight"
    if u is None or u in SIZE_WORDS:
        mult = SIZE_WORDS.get(u, 1.0)
        if piece_g:
            return q * piece_g * mult, "typical piece weight"
        if group in DEFAULT_PIECE_BY_GROUP and q <= 40:
            return q * DEFAULT_PIECE_BY_GROUP[group] * mult, "rough group default"
    return None, "weight unknown"

# --------------------------------------------------------------------------------------------------
# 4. Footprint of a recipe
# --------------------------------------------------------------------------------------------------
def parse_recipe(text: str, store: Store) -> pd.DataFrame:
    """One row per non-empty line: matched ingredient, grams, emission factor, kg CO2e."""
    rows = []
    for raw in str(text).splitlines():
        if not raw.strip():
            continue
        p = parse_line(raw)
        name = store.resolve(p["text"])
        row = store.ing.loc[name] if name else None
        grams, how = to_grams(p, name, row)
        factor = float(row["factor"]) if row is not None and pd.notna(row["factor"]) else 0.0
        status = "ok"
        if name is None:
            status = "ingredient not recognised"
        elif grams is None:
            status = how
        elif row is not None and pd.isna(row["factor"]):
            status = "no emission factor (assumed ~0, as in Deliverable 1)"
        rows.append({
            "line": raw.strip(), "ingredient": name, "grams": None if grams is None else round(grams, 1),
            "how": how, "category": None if row is None else row["category"],
            "sub_class": None if row is None else row["sub_class"], "factor": factor,
            "kg_co2e": 0.0 if grams is None else round(grams / 1000 * factor, 4), "status": status,
        })
    return pd.DataFrame(rows)


def co2_saved(grams: float, f_orig: float, f_sub: float) -> float:
    """CO2e saved in kg:  weight in kg x (original factor - substitute factor)."""
    return grams / 1000.0 * (f_orig - f_sub)


# --------------------------------------------------------------------------------------------------
# 5. Substitutes
# --------------------------------------------------------------------------------------------------
def raw_neighbours(store: Store, name: str, k: int = 20) -> pd.DataFrame:
    """Step 1 only: nearest ingredients by embedding cosine similarity, no filtering."""
    if name not in store.vidx:
        return pd.DataFrame()
    sims = store.emb @ store.emb[store.vidx[name]]
    order = np.argsort(-sims)
    out = []
    for j in order:
        v = store.vocab[j]
        if v == name or v not in store.names:
            continue
        r = store.ing.loc[v]
        out.append({"substitute": v, "similarity": float(sims[j]), "category": r["category"],
                    "sub_class": r["sub_class"], "factor": r["factor"]})
        if len(out) == k:
            break
    return pd.DataFrame(out)
def suggest(store: Store, name: str, grams: float | None = None, top: int = 5,
            max_per_category: int = MAX_PER_CATEGORY, min_sim: float = MIN_SIMILARITY) -> pd.DataFrame:
    cols = ["substitute", "similarity", "category", "factor", "factor_saving", "co2e_saved_kg"]
    if name not in store.ing.index or name not in store.vidx:
        return pd.DataFrame(columns=cols)
    o = store.ing.loc[name]
    if pd.isna(o["factor"]) or pd.isna(o["sub_class"]) or PROCESSED.search(name):
        return pd.DataFrame(columns=cols)
    sims = store.emb[store.cand_idx] @ store.emb[store.vidx[name]]
    ok = (store.cand_sub_class == o["sub_class"]) & (store.cand_factor <= np.minimum((1 - MIN_REDUCTION) * o["factor"], o["factor"] - MIN_ABS_REDUCTION)) & (sims >= min_sim)
    ok &= store.cand.index.values != name
    idx = np.where(ok)[0]
    idx = idx[np.argsort(-sims[idx])]
    out, per_cat = [], {}
    for j in idx:
        cat = store.cand_category[j]
        if per_cat.get(cat, 0) >= max_per_category:
            continue
        per_cat[cat] = per_cat.get(cat, 0) + 1
        f = float(store.cand_factor[j])
        out.append({"substitute": store.cand.index[j], "similarity": float(sims[j]), "category": cat, "factor": f,
                    "factor_saving": float(o["factor"]) - f,
                    "co2e_saved_kg": None if grams is None else co2_saved(grams, float(o["factor"]), f)})
        if len(out) == top:
            break
    return pd.DataFrame(out, columns=cols)


def swap_plan(store: Store, recipe: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in recipe.iterrows():
        if r["ingredient"] is None or r["grams"] is None or pd.isna(r["grams"]):
            continue
        s = suggest(store, r["ingredient"], grams=float(r["grams"]), top=1)
        if len(s):
            t = s.iloc[0]
            rows.append({"row": i, "ingredient": r["ingredient"], "grams": float(r["grams"]), "substitute": t["substitute"],
                         "similarity": float(t["similarity"]), "kg_co2e_before": float(r["kg_co2e"]),
                         "kg_co2e_saved": float(t["co2e_saved_kg"])})
    return pd.DataFrame(rows, columns=["row", "ingredient", "grams", "substitute", "similarity", "kg_co2e_before",
                                       "kg_co2e_saved"])