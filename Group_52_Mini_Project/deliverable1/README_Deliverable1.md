# CO₂ook · Deliverable 1 — Recipe footprints and ingredient ontology

Group 52 · Raj Singh

This notebook estimates the farm-to-shop greenhouse gas footprint of Food.com recipes. It joins ingredient amounts to food emission factors and exports the recipe, ingredient-line and ontology tables used by Deliverables 2 and 3.

## Start here

Extract the full project ZIP and open a terminal in the extracted `co2ook/` folder. The raw inputs and the saved results are included. To inspect results directly, open `deliverable1/data/clean/recipes_clean.csv`. To rebuild them, run the following commands in a Python environment, then choose **Run All Cells** in Jupyter.

```bash
cd deliverable1
python -m pip install jupyterlab numpy pandas matplotlib rapidfuzz
python -m jupyterlab Deliverable_1.ipynb
```

Run the notebook with `deliverable1/` as the working directory. It reads `../data/raw/recipes.csv` and `../data/raw/emissions.csv` and writes the CSVs and figures into the current directory's output folders. RapidFuzz enables optional fuzzy name matching. Running the notebook regenerates the output files.

## How a recipe gets a footprint

1. Read the Food.com file in chunks and sample up to 50,000 recipes with seed 42. Parse each ingredient's quantity, unit and name. Convert amounts to grams using unit conversions, densities or piece weights. Selected cooked and canned staples use a dry-weight equivalent.
2. Map ingredient names into a three-level hierarchy of group, category and ingredient. Link categories to global emission factors from Poore and Nemecek via Our World in Data, with additional factors documented in the notebook.
3. Multiply each ingredient's kilograms by its factor in kg CO₂e/kg. Sum the contributions for the recipe and divide by servings for the per-serving estimate.
4. Keep recipes with gram estimates for at least 80% of lines requiring an amount and factors for at least 80% of measured mass. Further checks require a positive footprint and serving count, at least 30 g total and at most 3,000 g per serving.

## Where to find the results

Paths below are relative to `deliverable1/`.

| File | Contents and downstream use |
|---|---|
| `data/clean/recipes_clean.csv` | One row per retained recipe, including ID, semicolon-separated ingredients, servings and footprint. Supplies the D2 targets and the D3 recipe corpus. |
| `data/clean/lines_linked.csv` | Ingredient lines from processed recipes, including raw text, grams, conversion method, category, factor and estimated emissions. Join to retained recipes on `id` when analysing the final cohort. |
| `data/clean/ontology.csv` | Ingredient-to-category mapping, factor and source. The optional `factor_override` and `reviewed` columns support manual corrections. |
| `data/clean/ontology_tree.txt` | Readable view of the ingredient hierarchy. |
| `figures/` | Exploratory plots, including `eda_6_emissions_by_group.png`, and a weight check against Food.com serving information. |

## Saved run

Of 49,997 processed recipes, 46,179 passed the filters (92.4%). The parser converted 93.5% of 471,219 ingredient lines to grams. Among retained recipes, 99.7% of measured ingredient mass had a factor. The median footprint was 1.12 kg CO₂e per serving and the mean was 3.17. Meat accounted for 62.9% of estimated emissions.

The notebook independently recalculates 300 recipe totals as an arithmetic check. Global average factors and estimated ingredient weights limit the accuracy of individual footprints. The boundary runs from farm to shop and excludes home cooking, refrigeration, food waste and shopping travel.
