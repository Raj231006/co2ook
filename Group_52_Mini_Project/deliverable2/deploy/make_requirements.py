"""Writes requirements.txt with the library versions of the Python you are running now.
Run it with the SAME Python that ran Deliverable_2.ipynb, so the saved model loads in the deployed service:
    python3 make_requirements.py
"""
import importlib.metadata as md

pins = [f"{p}=={md.version(p)}" for p in ("numpy", "scipy", "scikit-learn", "joblib")]
pins += ["fastapi", "uvicorn", "pydantic>=2"]
open("requirements.txt", "w").write("\n".join(pins) + "\n")
print("\n".join(pins))
print("\nSaved requirements.txt")
