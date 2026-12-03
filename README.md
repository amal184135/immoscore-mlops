## Lancer le pipeline

Depuis la racine du dépôt (venv activé, `pip install -r requirements.txt`) :

```bash
python src/data_process.py   # data/raw/train.csv -> data/processed/house_prices_clean.csv
python src/split.py          # -> data/processed/train.csv et test.csv
python src/train.py          # -> models/model.pkl
python src/eval.py           # -> reports/metrics.json
```

Tous les paramètres (`corr_threshold`, `test_size`, `n_bins`, `seed`, chemins) sont dans `params.yaml`.

## Reproductibilité

La chaîne complète a été lancée deux fois avec `python src/check_reproducibility.py` :

| Run | RMSE train | RMSE test | R² test |
|---|---|---|---|
| 1 | 37,946.48 | 28,782.89 | 0.8703 |
| 2 | 37,946.48 | 28,782.89 | 0.8703 |

Le RMSE est identique sur les deux exécutions (seed = 42) et correspond aux résultats du notebook `house_prices_poc.ipynb`.