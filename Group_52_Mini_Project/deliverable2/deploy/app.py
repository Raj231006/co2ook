"""CO2ook footprint predictor: a small web API around the model trained in Deliverable_2.ipynb.

Run locally:   uvicorn app:app --port 7860      then open  http://127.0.0.1:7860/docs
"""
from typing import List, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from predictor import MAIN_TARGET, FootprintPredictor

predictor = FootprintPredictor()
UNITS = {"footprint_kg_per_serving": "kg CO2e per serving", "kg_per_kg": "kg CO2e per kg of food"}

app = FastAPI(
    title="CO2ook footprint predictor",
    version="1.0.0",
    description=("Predicts the estimated carbon footprint of a recipe from its **ingredient names only** (no quantities). "
                 "Trained on the footprints computed in Deliverable 1 (Food.com recipes, Poore & Nemecek emission "
                 "factors). Predictions are estimates of those computed values, not measurements."),
)


class RecipeIn(BaseModel):
    ingredients: List[str] = Field(..., min_length=1, max_length=60,
                                   examples=[["ground beef", "onion", "garlic", "tomato", "kidney bean", "chili powder"]])
    target: Literal["footprint_kg_per_serving", "kg_per_kg"] = MAIN_TARGET


class PredictionOut(BaseModel):
    target: str
    unit: str
    prediction: float = Field(..., description="Prediction of the best model, in the unit given")
    model: str
    all_models: dict
    median_recipe_in_training_data: float
    ratio_to_median: float
    known_ingredients: List[str]
    unknown_ingredients: List[str]
    note: str


@app.get("/")
def info():
    return {"service": "CO2ook footprint predictor", "docs": "/docs", "predict": "POST /predict",
            "best_model": predictor.best_model, "targets": UNITS, "ingredients_known": len(predictor.names)}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ingredients")
def ingredients(q: str = Query(..., min_length=1, description="text to search for"), limit: int = Query(20, ge=1, le=100)):
    """Search the ingredient names the model knows (use these names in /predict)."""
    return {"query": q, "matches": predictor.search(q, limit)}


@app.post("/predict", response_model=PredictionOut)
def predict(recipe: RecipeIn):
    out = predictor.predict(recipe.ingredients, recipe.target)
    if not out["known_ingredients"]:
        raise HTTPException(422, detail={"message": "None of the ingredients is known to the model.",
                                         "unknown_ingredients": out["unknown_ingredients"],
                                         "hint": "Use GET /ingredients?q=... to find valid names."})
    best = predictor.best_model
    value = out["predictions"][best]
    ref = predictor.reference_median[recipe.target]
    note = "Estimate from ingredient names only; amounts and servings are unknown to the model."
    if out["unknown_ingredients"]:
        note += " Some ingredients were not recognised and were ignored."
    return PredictionOut(target=recipe.target, unit=UNITS[recipe.target], prediction=round(value, 4), model=best,
                         all_models={k: round(v, 4) for k, v in out["predictions"].items()},
                         median_recipe_in_training_data=round(ref, 4), ratio_to_median=round(value / ref, 3),
                         known_ingredients=out["known_ingredients"], unknown_ingredients=out["unknown_ingredients"],
                         note=note)
