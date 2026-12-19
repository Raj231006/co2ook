import os
import pandas as pd
import requests
import streamlit as st
import core

st.set_page_config(page_title="CO2ook: lower-carbon swaps", page_icon="🌱", layout="wide")

EXAMPLES = {
    "Beef chilli": "500 g ground beef\n1 onion, chopped\n2 cloves garlic\n1 (14 ounce) can kidney beans\n"
                   "1 (14 ounce) can diced tomatoes\n1 tablespoon chili powder\n2 tablespoons olive oil\n1 cup white rice\nsalt",
    "Creamy chicken pasta": "1 lb boneless skinless chicken breasts\n8 oz pasta\n1 cup heavy cream\n1/2 cup milk\n"
                            "2 tablespoons butter\n1 cup parmesan cheese\n2 cloves garlic\nsalt and pepper",
    "Pancakes": "2 cups all-purpose flour\n2 cups milk\n2 eggs\n3 tablespoons butter\n2 tablespoons sugar\n"
                "2 teaspoons baking powder\n1 pinch salt",
    "Lamb curry": "600 g lamb\n2 onions\n3 cloves garlic\n1 inch ginger\n1 cup plain yogurt\n2 tablespoons vegetable oil\n"
                  "2 tomatoes\n1 tablespoon curry powder\n1 cup basmati rice",
}
DEFAULT_API = os.environ.get("CO2OOK_API_URL", "https://co2ook-predictor.onrender.com")
@st.cache_resource(show_spinner="Loading ingredient data ...")
def get_store():
    return core.Store()
def ask_model(api_url: str, names: list[str]):
    try:
        r = requests.post(api_url.rstrip("/") + "/predict", json={"ingredients": names}, timeout=90)
        if r.status_code != 200:
            return None, f"the model service answered {r.status_code}: {r.text[:200]}"
        return float(r.json()["prediction"]), None
    except Exception as e:  # network error, sleeping free service, ...
        return None, f"could not reach the model service ({type(e).__name__})"
store = get_store()
with st.sidebar:
    st.header("Settings")
    servings = st.number_input("Servings in this recipe", min_value=1, max_value=50, value=4, step=1)
    st.markdown("---")
    use_model = st.checkbox("Cross-check with my Deliverable 2 model", value=False,
                            help="Calls the footprint-prediction web service. A free Render service may need about a minute to wake up.")
    api_url = st.text_input("Model service URL", value=DEFAULT_API) if use_model else DEFAULT_API
    st.markdown("---")
    st.caption("Emission factors: Poore & Nemecek (2018) via Deliverable 1. Swaps are ranked by ingredient-embedding "
               "similarity, limited to the same food class and a lower emission factor. Weights are estimates "
               "from the quantities typed in.")

st.title("🌱 CO₂ook: lower-carbon ingredient swaps")
st.write("Paste a recipe's ingredients, see its carbon footprint, and swap a high-emission ingredient for a similar "
         "lower-emission one.")
c1, c2 = st.columns([1, 2])
with c1:
    ex = st.selectbox("Start from an example", list(EXAMPLES) + ["(my own recipe)"])
with c2:
    st.caption("One ingredient per line, with quantity and unit, e.g. `200 g ground beef`, `2 cups milk`, `1 onion`. "
               "Plural forms and preparation words (\"chopped\") are fine.")
text = st.text_area("Ingredients", value=EXAMPLES.get(ex, ""), height=230, key=f"text_{ex}",
                    placeholder="500 g ground beef\n1 onion\n2 cups milk")
if not text.strip():
    st.info("Type or paste ingredients above to begin.")
    st.stop()

recipe = core.parse_recipe(text, store)
ok = recipe[recipe.grams.notna() & recipe.ingredient.notna()]
total = float(recipe.kg_co2e.sum())
st.subheader("1 · Footprint of the recipe")
m1, m2, m3 = st.columns(3)
m1.metric("Total", f"{total:.2f} kg CO₂e")
m2.metric("Per serving", f"{total / servings:.2f} kg CO₂e")
m3.metric("Ingredients counted", f"{len(ok)} of {len(recipe)} lines")
show = recipe.rename(columns={"line": "Line you typed", "ingredient": "Matched ingredient", "grams": "Grams",
                              "factor": "kg CO₂e per kg", "kg_co2e": "kg CO₂e", "status": "Note"})
st.dataframe(show[["Line you typed", "Matched ingredient", "Grams", "kg CO₂e per kg", "kg CO₂e", "Note"]], hide_index=True)
if (recipe.status != "ok").any():
    st.warning("Lines marked in the Note column are counted as 0 kg CO₂e (unknown ingredient or weight, or an "
               "ingredient with no emission factor such as spices). Add a quantity or rename the ingredient to include them.")

by_ing = ok.groupby("ingredient").kg_co2e.sum().sort_values(ascending=False)
if len(by_ing) and by_ing.sum() > 0:
    st.bar_chart(by_ing.head(10).rename("kg CO₂e"), horizontal=True)
st.subheader("2 · Swap one ingredient")
plan = core.swap_plan(store, recipe)
if plan.empty:
    st.info("No ingredient in this recipe has a lower-carbon substitute in the same food class. "
            "Try ingredients such as meat, fish, milk or rice with quantities.")
    st.stop()

swappable = plan.sort_values("kg_co2e_before", ascending=False).drop_duplicates("ingredient")
picked = st.selectbox("Ingredient to replace (largest emitters first)", list(swappable.ingredient),
                      format_func=lambda n: f"{n}  ({swappable.set_index('ingredient').at[n, 'kg_co2e_before']:.2f} kg CO₂e)")
grams_picked = float(ok[ok.ingredient == picked].grams.sum())
f_orig = float(store.ing.at[picked, "factor"])
subs = core.suggest(store, picked, grams=grams_picked, top=5)
st.caption(f"Replacing {grams_picked:.0f} g of **{picked}** ({f_orig:.2f} kg CO₂e/kg, class: {store.ing.at[picked, 'sub_class']}).")

table = subs.assign(new_total=total - subs.co2e_saved_kg, pct=100 * subs.co2e_saved_kg / total if total else 0)
table = table.rename(columns={"substitute": "Substitute", "similarity": "Similarity", "category": "Ontology category",
                              "factor": "kg CO₂e per kg", "co2e_saved_kg": "CO₂e saved (kg)", "new_total": "Recipe after swap (kg)",
                              "pct": "Recipe reduction (%)"})
st.dataframe(table[["Substitute", "Similarity", "Ontology category", "kg CO₂e per kg", "CO₂e saved (kg)",
                    "Recipe after swap (kg)", "Recipe reduction (%)"]].round(2), hide_index=True)

choice = st.selectbox("Compare with", list(subs.substitute))
row = subs.set_index("substitute").loc[choice]
saved = float(row.co2e_saved_kg)
a, b, c = st.columns(3)
a.metric("Before", f"{total:.2f} kg CO₂e")
b.metric("After", f"{total - saved:.2f} kg CO₂e", delta=f"-{saved:.2f} kg", delta_color="inverse")
c.metric("Saved", f"{100 * saved / total:.0f} %" if total else "-")

orig_kg = float(by_ing.get(picked, 0))
others = by_ing.drop(picked, errors="ignore")
parts = {n: float(v) for n, v in others.head(6).items()}
if len(others) > 6:
    parts["other ingredients"] = float(others.iloc[6:].sum())
before_bar = {**parts, f"{picked} (original)": orig_kg, f"{choice} (substitute)": 0.0}
after_bar = {**parts, f"{picked} (original)": 0.0, f"{choice} (substitute)": orig_kg - saved}
chart = pd.DataFrame([before_bar, after_bar], index=["1 · Before", "2 · After"])
st.caption("Footprint by ingredient (kg CO₂e), before and after the swap.")
st.bar_chart(chart)

# ------------------------------------------------------------------------------------------------ whole recipe
st.subheader("3 · Swap several ingredients at once")
st.caption("For each ingredient with a valid swap, the most similar lower-carbon substitute is proposed. Untick any you don't like.")
ed = swappable[["ingredient", "grams", "substitute", "similarity", "kg_co2e_before", "kg_co2e_saved"]].copy()
ed.insert(0, "Apply", True)
ed = ed.rename(columns={"ingredient": "Ingredient", "grams": "Grams", "substitute": "Substitute", "similarity": "Similarity",
                        "kg_co2e_before": "Before (kg)", "kg_co2e_saved": "Saved (kg)"}).round(2)
edited = st.data_editor(ed, hide_index=True, disabled=["Ingredient", "Grams", "Substitute", "Similarity", "Before (kg)", "Saved (kg)"],
                        column_config={"Apply": st.column_config.CheckboxColumn("Apply", default=True)},
                        key=f"plan_{hash(text)}_{servings}")
saved_all = float(edited.loc[edited["Apply"], "Saved (kg)"].sum())
after_total = total - saved_all
d1, d2, d3 = st.columns(3)
d1.metric("Recipe before", f"{total:.2f} kg CO₂e")
d2.metric("Recipe after", f"{after_total:.2f} kg CO₂e", delta=f"-{saved_all:.2f} kg", delta_color="inverse")
d3.metric("Per serving after", f"{after_total / servings:.2f} kg CO₂e")
st.bar_chart(pd.DataFrame({"kg CO₂e": [total, after_total]}, index=["1 · Before", "2 · After"]))
if use_model:
    st.subheader("Cross-check with the Deliverable 2 model")
    st.caption("The model sees ingredient names only (no quantities). It estimates the footprint per serving that "
               "Deliverable 1's calculation would give, so it should be in the same ballpark, not identical.")
    if st.button("Ask the model"):
        names_before = sorted(set(ok.ingredient))
        swap_map = dict(zip(edited.loc[edited["Apply"], "Ingredient"], edited.loc[edited["Apply"], "Substitute"]))
        names_after = sorted({swap_map.get(n, n) for n in names_before})
        with st.spinner("Waiting for the model service (a sleeping free service can take about a minute) ..."):
            p_before, e1 = ask_model(api_url, names_before)
            p_after, e2 = ask_model(api_url, names_after) if not e1 else (None, e1)
        if e1 or e2:
            st.error(f"Model check failed: {e1 or e2}. The swap results above do not depend on it.")
        else:
            x, y, z = st.columns(3)
            x.metric("Model: before", f"{p_before:.2f} kg/serving")
            y.metric("Model: after (swaps from section 3)", f"{p_after:.2f} kg/serving")
            z.metric("This app: before", f"{total / servings:.2f} kg/serving")

with st.expander("How this works and its limits"):
    st.markdown(
        "- **Similarity**: ingredient embeddings (PPMI + SVD on 46,000 Food.com recipes). Ingredients used in similar recipes are close.\n"
        "- **Same food class**: protein ↔ protein, milk ↔ plant milks, fats ↔ fats, and so on, using the Deliverable 1 ontology.\n"
        "- **Lower emissions**: the substitute's emission factor must be below the original's.\n"
        "- **CO₂e saved** = weight in kg × (original factor − substitute factor); the substitute is assumed to replace the original gram for gram.\n"
        "- **Limits**: swaps are suggestions from recipe statistics, not tested recipes; cooking quantities may need adjusting "
        "(for example, beans are not a gram-for-gram match for beef in every dish). Emission factors are global averages.")
