# Checking that it works (Deliverable 3, section 5)

Numbers come from `scripts/evaluate.py` (`eval/results.json`). Data: the 46,179 Deliverable 1 recipes and the 1,447 ingredients
that have an emission factor, an embedding and appear in ≥ 15 recipes.

## 1. Do suggested substitutes stay in the same category?

| | Share in the same food class |
|---|---|
| Raw embedding neighbours (top 10), before any filter | **46.6 %** (top-1: 59.5 %) |
| Chance (a random priced ingredient) | 14.7 % |
| After the ontology filter | **100 %** (by construction; checked in `tests/`) |

Embedding similarity alone is about three times better than chance at staying in class, but it is far from enough: more than half
of the raw neighbours are *used together with* the ingredient rather than *interchangeable with it* (milk's nearest neighbours are
egg, flour, sugar). That is why the ontology filter is essential, not decoration. The same-class rate is lowest for fats & oils
(19 %), milk (22 %) and wine/alcohol (23 %), and highest for fruit (60 %), vegetables (57 %) and protein (52 %)
(`same_class_by_class.csv`). Measured against the raw ontology instead of the food classes, only 32.5 % of neighbours share the
*category* and 47.3 % the *group*.

Coverage: of the 583 common ingredients that have at least one lower-carbon candidate in their class, 518 (89 %) receive at least
one valid suggestion (mean 6.9 valid substitutes within the top 10). The rest have candidates only with similarity below 0.05.

## 2. Average CO₂e saved

Saving per kg of the swapped ingredient, top-ranked suggestion: mean 10.4, **median 2.2** kg CO₂e/kg.
Applied to the real quantities in the recipes (top-ranked swap for every line that has one, 103,798 lines in 42,318 recipes):

| | Mean | Median |
|---|---|---|
| Saved per swap | **3.20 kg CO₂e** (4.02 kg for lines over 50 g) | 0.29 kg |
| Recipe with its single largest swap applied | 7.4 kg = **31 %** of the recipe | 22.9 % |
| Recipe with all top-ranked swaps applied | 7.9 kg = **37 %** of the recipe | 32 % |

The mean is dominated by beef and lamb (beef is 99.5 kg CO₂e/kg in the factors used), so the median is the better "typical swap".
Mean recipe footprint of these recipes is 14.2 kg. Savings are upper bounds in one respect: they assume the substitute replaces the
original gram for gram.

## 3. Quality of the ranking (hand-made swap lists)

I wrote lists of culinary-acceptable substitutes and measured whether any appears in the top 5. "Random" picks 5 candidates at random
from all valid ones (same class, lower emissions), i.e. what you would get without the embeddings.

| Set | Ingredients | hit@1 | hit@5 | precision@5 | random hit@5 |
|---|---|---|---|---|---|
| Tuning set (used to choose the embedding settings) | 26 | 0.69 | 1.00 | 0.38 | 0.39 |
| **Held-out set** (written after settings were frozen) | 20 | 0.55 | **0.80** | 0.35 | 0.41 |

The held-out number is the honest one: the embeddings roughly double the chance of a sensible swap in the top 5 (0.80 vs 0.41).
Small sets, and my lists are not exhaustive (my list for prawn omitted mussel/squid/scallop, and for sweet butter omitted shortening — both fine
swaps), so precision is understated. For the milk class there are only 5 candidates, so random is trivially 1.0 there.
Settings tried on the tuning set: dimension, singular-value weighting, context smoothing, minimum recipe count (`scripts/tune.py`).

## 4. Manual review of common swaps (my culinary judgement)

Verdict: ✔ sensible, ~ plausible/depends on the dish, ✘ poor.

| Original | Top suggestions | Verdict |
|---|---|---|
| ground beef | ground turkey, kidney bean, ranch-style bean | ✔ (chilli, tacos, sauces) |
| lamb | chickpea, garbanzo bean, red lentil | ✔ (curries, stews) |
| pork chop | chicken breast, roasting chicken | ✔ |
| shrimp | crabmeat, clam, bay scallop | ✔ but only halves the footprint |
| milk | rice milk, soymilk, almond milk | ✔ |
| yogurt | coconut milk, soymilk, almond milk | ~ |
| butter | shortening, butter-flavour Crisco, margarine | ✔ for baking |
| olive oil | grapeseed oil, walnut oil, vegan margarine | ~ (valid, but only saves 1.6 kg/kg) |
| peanut | cashew, sesame seed, sunflower seed | ✔ |
| banana | applesauce, peach, apple | ✔ (applesauce in baking) |
| egg | soft tofu, chickpea flour | ~ (scrambles, vegan baking) |
| tuna | hard-boiled egg, chicken | ~ (salads) |
| ham | turkey, hard-boiled egg, chicken | ~ |
| steak | pork tenderloin, lamb chop, pork loin chop | ~ (lamb chop is lower than beef but still high-carbon) |
| beef | pork, lamb, ground pork | ~ (lamb saves 60 kg/kg but is still a high-emission choice) |
| chicken breast | black bean, firm tofu, fava bean | ~ (tofu fine; beans change the dish) |
| white rice | egg noodle, corn tortilla, flour tortilla | ~ (noodles ok; tortillas are not a side-dish swap) |
| sausage | pinto bean, turkey, chicken | ~ |
| turkey | cannellini bean, hard-cooked egg | ✘ weak |
| chicken | refried bean, black bean, hard-boiled egg | ✘ weak |
| bacon | lima bean, baked bean, butter bean | ✘ (beans are cooked *with* bacon, not instead of it; turkey bacon ranks lower) |
| salmon | edamame, ground chicken, chicken breast | ✘ weak |
| heavy cream, sour cream | almond milk, coconut milk / soymilk | ✘ for sour cream; ~ for cream (fat content differs; coconut milk is the better pick) |
| tomato | onion, garlic clove, garlic | ✘ (used together, not interchangeable) |
| ketchup | celery seed, celery salt, horseradish | ✘ (junk: condiments classed as vegetables) |
| potato, flour, bread, sugar | none | correct: already low, or nothing lower in class |
| cheese, coffee, chocolate | none | a limitation: no lower-carbon equivalent in the ontology |

## 5. Weak cases and known limitations (please keep these in the write-up)

* **Co-occurrence is not substitutability.** Embeddings trained on recipes learn "appears in the same dishes", so cooked-together
  pairs (bacon/beans, tomato/onion) can rank above true replacements. The class and emission filters reduce but do not remove this.
* **Whole-meal substitutions only.** Poultry → beans is a different dish, not a like-for-like swap; chicken, turkey and salmon
  have the weakest suggestions. Cheese has none.
* **Ranking is by similarity, not by saving.** So "beef → lamb" can appear: lower than beef, still high-carbon. The saving is shown
  next to every option so the user can judge.
* **Deliverable 1 mapping errors carry over.** Some prepared foods were keyword-mapped to a raw category (e.g. "beef broth" counts as
  beef at 99.5 kg CO₂e/kg, "hamburger bun" as beef). The app never offers swaps for or to such items (broth, sauce, bun, soup ...), but
  a recipe that contains them still gets the inflated footprint.
* **Emission factors are global averages, one per category**; local, seasonal or organic differences are not captured.
* **Food classes are a hand-made grouping** of the ontology (`core.FUNCTIONAL_CLASS`), chosen because factors are constant within a
  category. Different groupings would give different swaps.
* **Gram-for-gram assumption** and rough weights: "1 onion" or "2 cups milk" are converted with densities and piece weights learned
  from Deliverable 1's linked lines; unusual units fall back to rough defaults, and lines without a quantity count as 0.
* **Evaluation sets are small** (26 and 20 ingredients) and written by one person. The user-facing claim should be "usually
  sensible for common proteins, dairy and fats; weaker for poultry and vegetables", not "always correct".
* The optional Deliverable 2 cross-check could not be tested end to end from the build environment (no outbound access to the
  Render service); the request format follows the service's `/predict` schema (`{"ingredients": [...]}` → `prediction`, kg CO₂e per serving).
