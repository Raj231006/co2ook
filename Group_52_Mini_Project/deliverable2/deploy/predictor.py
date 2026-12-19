import re
from pathlib import Path
import joblib
import numpy as np
from scipy import sparse
MODEL_PATH = Path(__file__).with_name("footprint_models.joblib")
MAIN_TARGET = "footprint_kg_per_serving"
_KEEP_S = {"molasses", "hummus", "asparagus", "couscous", "swiss", "watercress", "grits", "cress", "lemongrass",
           "citrus", "bass", "gas"}
def _singular_word(w):
    if w in _KEEP_S or len(w) <= 3:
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

class FootprintPredictor:
    def __init__(self, path=MODEL_PATH):
        b = joblib.load(path)
        self.vocab, self.cats, self.grps = b["vocab"], b["cats"], b["grps"]
        self.cat_of, self.grp_of, self.top_dense = b["cat_of"], b["grp_of"], b["top_dense"]
        self.scalers, self.models, self.targets = b["scalers"], b["models"], b["targets"]
        self.best_model, self.caps, self.reference_median = b["best_model"], b["caps"], b["reference_median"]
        self.vidx = {v: i for i, v in enumerate(self.vocab)}
        self.cidx = {c: i for i, c in enumerate(self.cats)}
        self.gidx = {g: i for i, g in enumerate(self.grps)}
        self.tidx = {v: i for i, v in enumerate(self.top_dense)}
        self.names = sorted(self.cat_of)               # every ingredient name the model knows

    # ---- names ---------------------------------------------------------------------------------
    def resolve(self, name):
        #Map a user-typed name to a known ingredient name (lower case, plural -> singular), or None.
        n = re.sub(r"\s+", " ", str(name).strip().lower())
        if n in self.cat_of:
            return n
        s = " ".join(_singular_word(w) for w in n.split())
        return s if s in self.cat_of else None

    def search(self, q, limit=20):
        q = q.strip().lower()
        hits = [n for n in self.names if q in n]
        return sorted(hits, key=lambda n: (not n.startswith(q), len(n), n))[:limit]

    # ---- features (same as the notebook's featurize) --------------------------------------------
    def _features(self, names):
        X_cat = np.zeros((1, len(self.cats) + len(self.grps) + 1), dtype=np.float32)
        X_top = np.zeros((1, len(self.top_dense)), dtype=np.float32)
        cols = []
        for i in names:
            if i in self.vidx:
                cols.append(self.vidx[i])
            X_cat[0, self.cidx[self.cat_of[i]]] += 1
            X_cat[0, len(self.cats) + self.gidx[self.grp_of[i]]] += 1
            if i in self.tidx:
                X_top[0, self.tidx[i]] = 1
        X_cat[0, -1] = len(names)
        X_ing = sparse.csr_matrix((np.ones(len(cols), dtype=np.float32), ([0] * len(cols), cols)),
                                  shape=(1, len(self.vocab)))
        return X_ing, X_cat, X_top

    # ---- prediction -----------------------------------------------------------------------------
    def predict(self, ingredients, target=MAIN_TARGET):
        if target not in self.models:
            raise ValueError(f"unknown target '{target}'. Choose one of {list(self.models)}")
        known, unknown = [], []
        for raw in ingredients:
            r = self.resolve(raw)
            (known if r else unknown).append(r or str(raw))
        known = sorted(set(known))
        if not known:
            return {"known_ingredients": [], "unknown_ingredients": unknown, "predictions": {}}
        X_ing, X_cat, X_top = self._features(known)
        m, cap = self.models[target], self.caps[target]
        X2 = sparse.hstack([X_ing, sparse.csr_matrix(self.scalers[target].transform(X_cat))]).tocsr()
        preds = {
            "Ridge - ingredients": m["Ridge - ingredients"].predict(X_ing),
            "Ridge - ingredients + categories": m["Ridge - ingredients + categories"].predict(X2),
            "Gradient boosting": m["Gradient boosting"].predict(np.hstack([X_cat, X_top])),
        }
        preds = {k: float(np.clip(np.expm1(v), 0, cap)[0]) for k, v in preds.items()}
        return {"known_ingredients": known, "unknown_ingredients": unknown, "predictions": preds}
