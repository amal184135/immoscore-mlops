"""Étapes 4-5 : séparer X / y et découper en train / test, stratifié par quantiles de la cible."""
import pandas as pd
from sklearn.model_selection import train_test_split

from common import load_params, path


def main():
    params = load_params(__doc__)
    data, sp = params["data"], params["split"]
    target = data["target"]

    df = pd.read_csv(path(data["processed"]))
    X, y = df.drop(columns=[target]), df[target]

    # Bins de la cible utilisés uniquement pour stratifier
    y_bins = pd.qcut(y, q=sp["n_bins"], labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=sp["test_size"], random_state=sp["seed"], stratify=y_bins
    )

    train_out, test_out = path(data["train"]), path(data["test"])
    train_out.parent.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{target: y_train}).to_csv(train_out, index=False)
    X_test.assign(**{target: y_test}).to_csv(test_out, index=False)

    print("Train :", X_train.shape, "| Test :", X_test.shape)
    print(f"Moyenne {target}  train : {round(y_train.mean())} | test : {round(y_test.mean())}")
    print(f"Sauvegardés : {train_out}, {test_out}")


if __name__ == "__main__":
    main()