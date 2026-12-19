# CO₂ook — low-carbon ingredient substitution app (Deliverable 3)

A Streamlit web app. You paste a recipe's ingredients; it shows the recipe's carbon footprint, suggests lower-carbon
substitutes for a high-emission ingredient, and tells you how much CO₂e the swap saves (per swap and for the whole recipe),
with a before/after chart.

```
app.py                 the web app (Streamlit)
core.py                all logic: reading ingredient lines, footprint, substitutes, CO2e saved
data/
  ingredients.csv        8,352 ontology ingredients: group, category, food class, emission factor, density, piece weight
  embeddings.npz         ingredient embeddings trained on 46,179 recipes
  similarity_table.csv   OUTPUT 1: top-20 most similar ingredients for each of 1,447 common ingredients (unfiltered)
  valid_substitutes.csv  OUTPUT 2: the same candidates after the ontology + emission filters (top 10)
scripts/               build_data.py (embeddings + tables), evaluate.py, tune.py, gold_swaps.py, smoke_app.py
eval/                  REPORT.md (checks, manual review, weak cases) + result tables
tests/                 unit tests (pytest)
requirements.txt       streamlit, pandas, numpy, requests
```

## User guide

1. **Enter the recipe.** Choose an example or "(my own recipe)", then type or paste one ingredient per line with a quantity and
   unit: `500 g ground beef`, `2 cups milk`, `1 (14 ounce) can kidney beans`, `1 onion, chopped`. Plurals and words like
   "chopped" are fine. Set the number of servings in the sidebar.
2. **Read the footprint (section 1).** The table shows what each line was matched to, its weight in grams, its emission factor
   and its kg CO₂e. Lines in the *Note* column could not be fully counted (unknown ingredient or weight, or an ingredient such as a
   spice that has no emission factor) and count as 0, as in Deliverable 1. Fix them by adding a quantity or using a more common name.
3. **Swap one ingredient (section 2).** Pick the ingredient to replace (biggest emitters first). The table lists the top 5
   substitutes with similarity, emission factor, CO₂e saved, and the recipe total after the swap. Pick one to see the
   before/after numbers and chart.
4. **Swap several at once (section 3).** The most similar substitute is proposed for every ingredient that has one. Untick any you
   do not want; the whole-recipe saving updates.
5. **Optional model cross-check.** Tick *Cross-check with my Deliverable 2 model* in the sidebar to compare with the footprint
   predicted by the Deliverable 2 web service (it sees names only, no quantities). A free Render service may need ~1 minute to wake up.

**Reading the results.** CO₂e saved = weight in kg × (original factor − substitute factor), i.e. the substitute replaces the
original gram for gram. Suggestions come from recipe statistics, not from tested recipes: check that the swap works in your dish
and adjust quantities.

## How it works
1. **Similar ingredients.** Ingredient embeddings: a PPMI co-occurrence matrix over the 46,179 recipes, factorised by truncated SVD
   (200 dimensions). Skip-gram word2vec implicitly factorises such a matrix (Levy & Goldberg, 2014); doing it directly needs no
   extra libraries and is deterministic. Ingredients used in similar recipes get similar vectors; candidates are ranked by cosine similarity.
2. **Sensible swaps.** A substitute must (a) be in the same *food class*, (b) have an emission factor at least 15 % **and** at
   least 0.25 kg CO₂e/kg lower than the original, (c) be priced, seen in ≥ 15 recipes and not a prepared item (broth, sauce, bun ...).
   The Deliverable 1 ontology gives every ingredient a group and category, but **one emission factor per category**, so a swap
   inside one category can never save anything. The food classes are therefore small groups of ontology categories, defined in
   `core.FUNCTIONAL_CLASS` — e.g. *Protein* = meat + fish + eggs + pulses + tofu (so beef → chickpea is allowed), *Milk & plant
   milks* = milk, cream, yogurt + soy/almond/coconut/rice milk, *Fats & oils* = butter, margarine, oils. Cheese, coffee, chocolate and
   sugar are classes of their own, so they get no suggestions (nothing lower-carbon exists inside them in the data).
3. **CO₂e saved.** `core.co2_saved(grams, f_orig, f_sub)`; recipe totals before/after are sums over lines.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Use Deployed app using streamlit
link- "https://co2ook-site-m4mdg9em4k5frf8bolvn6q.streamlit.app/"

## Rebuild the data and the evaluation (optional)
```
python3 scripts/build_data.py ../deliverable1/data/clean    # embeddings + the two tables
python3 scripts/evaluate.py   ../deliverable1/data/clean    # writes eval/results.json
python3 -m pytest tests
```
