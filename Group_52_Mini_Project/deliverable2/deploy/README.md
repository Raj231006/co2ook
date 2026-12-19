# CO2ook footprint predictor — Deliverable 2 model as a web API

A small FastAPI service that predicts a recipe's **estimated carbon footprint from ingredient names only** (no
quantities), using the models trained in `Deliverable_2.ipynb`.

| File | Purpose |
|---|---|
| `predictor.py` | loads the saved model and builds the features exactly as the notebook does |
| `app.py` | the web API (`/predict`, `/ingredients`, `/health`, automatic test page at `/docs`) |
| `requirements.txt` | libraries (regenerate it, see step 1) |
| `smoke_test.py` | quick test of a running service |
| `make_requirements.py` | writes `requirements.txt` with the versions I trained with |
| `footprint_models.joblib` | model trained |

## 1. Prepare (once)
1. Run the updated `Deliverable_2.ipynb`. It writes `deliverable2/models/footprint_models.joblib`.
2. Copy that file into this folder (next to `app.py`).
3. In a terminal, in this folder, run **the same Python that ran the notebook**:
   ```
   python3 make_requirements.py
   ```
   This pins `scikit-learn`, `numpy`, `scipy` and `joblib` to your versions. A saved model should be loaded with the same
   scikit-learn version it was trained with.

## 2. Run on your laptop
```
pip install -r requirements.txt
python3 -m uvicorn app:app --port 7860
```
Open http://127.0.0.1:7860/docs, click **POST /predict → Try it out**, and send:
```json
{"ingredients": ["ground beef", "onion", "garlic", "tomato", "kidney bean", "chili powder"]}
```
Or in a second terminal: `python3 smoke_test.py http://127.0.0.1:7860`.

## 3. Deploy model can be run by link (deployed using render service)
link - "https://co2ook-predictor.onrender.com/docs"

Free Render services go to sleep after 15 minutes without requests, and the first request after that can take about a
minute. Check Render's current free-tier terms before you rely on it. The service used about 175 MB of memory in a test.



Use `GET /ingredients?q=beef` to search the ingredient names the model knows. Plural forms such as `tomatoes` are accepted.
Set `"target": "kg_per_kg"` to predict kg CO2e per kg of food instead of per serving.

## Limits
* The service predicts the footprint that Deliverable 1 **computes** (estimates from average emission factors), not real emissions.
* It sees ingredient names only, so quantities and number of servings are unknown to it; unusual recipes can be far off.
* Ingredient names must be the normalised names of Deliverable 1; unknown names are ignored and reported.
