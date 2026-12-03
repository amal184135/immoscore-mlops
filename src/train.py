"""Étapes 6 et 8 : sélection des features par corrélation, régression linéaire, sauvegarde model.pkl."""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from common import load_params, path


def select_features(X: pd.DataFrame, y: pd.Series, threshold: float) -> list:
    """Garde les features dont |corr avec la cible| >= threshold (calculée sur le train seulement)."""
    corr = X.corrwith(y).abs().fillna(0)
    selected = corr[corr >= threshold].index.tolist()
    if not selected:
        raise ValueError(f"Aucune feature avec |corr| >= {threshold} : baisse corr_threshold.")
    return selected


def main():
    params = load_params(__doc__)
    target = params["data"]["target"]
    threshold = params["features"]["corr_threshold"]

    df = pd.read_csv(path(params["data"]["train"]))
    X_train, y_train = df.drop(columns=[target]), df[target]

    features = select_features(X_train, y_train, threshold)
    print(f"corr_threshold={threshold} -> {len(features)}/{X_train.shape[1]} features gardées")

    model = LinearRegression()
    model.fit(X_train[features], y_train)  # le modèle mémorise les features (feature_names_in_)
    print("Modèle entraîné :", model)

    model_out = path(params["train"]["model_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)

    # Vérification : rechargement + mêmes prédictions
    reloaded = joblib.load(model_out)
    assert np.allclose(reloaded.predict(X_train[features]), model.predict(X_train[features]))
    print(f"{model_out} sauvegardé et vérifié")


if __name__ == "__main__":
    main()