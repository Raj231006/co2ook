# CO₂ook — Low-carbon food swaps

Group 52 · Raj Singh

CO₂ook estimates a recipe's greenhouse gas footprint and shows how much an ingredient swap could save. The project includes the raw data, processed tables, trained prediction model and a Streamlit app. You can run the app directly from the extracted ZIP.

| Deliverable | Entry point | Result |
|---|---|---|
| **1 · Calculate footprints** | `deliverable1/Deliverable_1.ipynb` | Converts ingredient quantities to grams, assigns emission factors through a food ontology and produces a footprint for each retained recipe. |
| **2 · Predict from names** | `deliverable2/Deliverable_2.ipynb` and `deliverable2/deploy/app.py` | Trains models against D1 estimates and serves predictions for ingredient lists with unknown quantities. |
| **3 · Suggest swaps** | `deliverable3/app.py` | Uses ingredient co-occurrence and food classes to suggest lower-carbon substitutes and calculate savings at equal weight. |

## Try the swap app

Open the [hosted Streamlit app](https://co2ook-site-m4mdg9em4k5frf8bolvn6q.streamlit.app/) or run it locally. Start each command block below in the extracted `co2ook/` directory unless stated otherwise. Use a separate Python environment for the prediction service so its model dependencies keep their pinned versions.

```bash
cd deliverable3
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Choose **Beef chilli** and set four servings. The project example estimates 52.33 kg CO₂e for the whole recipe. Replacing 500 g of ground beef with ground turkey saves about 44.8 kg CO₂e. For your own recipe, enter one ingredient per line with a quantity and check the app's matches and weights. The optional D2 cross-check uses ingredient names only. The app calculates swap savings directly from ingredient weights and factors.

## Run the prediction API

The trained model is included at `deliverable2/deploy/footprint_models.joblib`.

```bash
cd deliverable2/deploy
python -m pip install -r requirements.txt
python -m uvicorn app:app --port 7860
```
"Use Python 3.12 for the Streamlit app"

Open the [local API documentation](http://127.0.0.1:7860/docs), or use the [hosted API documentation](https://co2ook-predictor.onrender.com/docs). In **POST /predict**, choose **Try it out** and submit:

```json
{"ingredients": ["ground beef", "onion", "garlic", "tomato", "kidney bean", "chili powder"]}
```

To point the local app's optional cross-check at this service, set `CO2OOK_API_URL=http://127.0.0.1:7860` in the app's environment before starting Streamlit.

## Reproduce the analysis

1. **D1.** From `deliverable1/`, install `jupyterlab numpy pandas matplotlib rapidfuzz` and open `Deliverable_1.ipynb` in JupyterLab. Run all cells. The notebook reads the two CSVs in `../data/raw/` and writes `data/clean/` and `figures/`. The ZIP already includes these outputs.
2. **D2.** From `deliverable2/`, install `jupyterlab pandas numpy matplotlib scipy scikit-learn joblib` and run all cells in `Deliverable_2.ipynb`. It reads the D1 cleaned tables, writes evaluation CSVs to `data/`, plots to `figures/` and the fitted model to `models/footprint_models.joblib`. To serve a retrained model, follow `deploy/README.md` to copy the model and pin the training-library versions.
3. **D3.** The app uses the bundled ingredient table, embeddings and swap tables under `deliverable3/data/`. To regenerate the tables and evaluation, or run the core tests, use the commands below with the app dependencies installed. The build and evaluation commands overwrite their respective generated outputs.

```bash
cd deliverable3
python -m pip install scipy pytest
python scripts/build_data.py ../deliverable1/data/clean
python scripts/evaluate.py ../deliverable1/data/clean
python -m pytest tests
```

## Results in the submission

| Stage | Saved result | Where to inspect it |
|---|---|---|
| D2 | On 9,236 test recipes, gradient boosting achieved a mean absolute error of 1.680 kg CO₂e per serving, compared with 2.626 for the median baseline. Log-scale R² was 0.624 for boosting and 0.590 for ridge with ontology categories. | `deliverable2/data/model_comparison_footprint_kg_per_serving.csv` |
| D3 | 42,318 of 46,179 recipes had a swap. Among those recipes, the best single swap reduced estimated footprint by 31.4% on average. An accepted substitute appeared in the top five for 16 of 20 held-out test pairs. | `deliverable3/eval/results.json` and `deliverable3/eval/REPORT.md` |

All three stages use D1's farm-to-shop accounting boundary. Its global average factors and estimated weights carry through to model targets and swap savings. D2 cannot account for changes in quantities when ingredient names stay the same. D3 assumes a gram-for-gram substitution, and a suggestion can change flavour, texture, nutrition or allergens.

All three deliverable have readme file in that folder
1)D1 readme in- deliverable1 folder
2)D2 readme in- deliverable2./deploy folder
3)D3 readme in- deliverable3 folder
""THIS IS FINAL README FILE""
