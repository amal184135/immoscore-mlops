"""Étapes 2-3 : charger train.csv, garder les variables numériques, supprimer les lignes incomplètes."""
import pandas as pd

from common import load_params, path


def process(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    df_num = df.select_dtypes(include="number").drop(columns=drop_cols, errors="ignore")
    return df_num.dropna()


def main():
    params = load_params(__doc__)["data"]
    src, dst = path(params["raw"]), path(params["processed"])
    if not src.exists():
        raise FileNotFoundError(f"{src} introuvable.")

    df = pd.read_csv(src)
    df_num = process(df, params["drop_cols"])
    print(f"Source  : {src}  shape={df.shape}")
    print(f"Colonnes numériques : {df_num.shape[1]} (cible incluse)")
    print(f"Lignes : {len(df)} -> {len(df_num)} (supprimées : {len(df) - len(df_num)})")

    dst.parent.mkdir(parents=True, exist_ok=True)
    df_num.to_csv(dst, index=False)
    print(f"Sauvegardé : {dst}")


if __name__ == "__main__":
    main()