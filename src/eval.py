"""Étape 7 : calculer RMSE, MAE et R² sur train et test, et les sauvegarder en JSON."""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from common import load_params, path


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def main():
    params = load_params(__doc__)
    target = params["data"]["target"]
    model = joblib.load(path(params["train"]["model_path"]))
    features = list(model.feature_names_in_)  # mêmes features qu'à l'entraînement

    def load_xy(key):
        df = pd.read_csv(path(params["data"][key]))
        return df[features], df[target]

    metrics = {
        "train": evaluate(model, *load_xy("train")),
        "test": evaluate(model, *load_xy("test")),
        "n_features": len(features),
        "params": {**params["features"], **params["split"]},
        "versions": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }

    for split in ("train", "test"):
        m = metrics[split]
        print(f"{split.upper():5} -> RMSE: {m['RMSE']:,.2f} | MAE: {m['MAE']:,.2f} | R²: {m['R2']:.4f}")

    out = path(params["eval"]["metrics_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(f"Métriques sauvegardées : {out}")


if __name__ == "__main__":
    main()