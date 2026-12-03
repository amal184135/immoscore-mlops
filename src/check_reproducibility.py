"""Lance deux fois la chaîne complète et vérifie que les métriques (RMSE...) sont identiques."""
import json
import subprocess
import sys

from common import ROOT, load_params, path

STEPS = ["data_process.py", "split.py", "train.py", "eval.py"]


def run_pipeline(params_file) -> dict:
    for step in STEPS:
        subprocess.run(
            [sys.executable, str(ROOT / "src" / step), "--params", str(params_file)],
            check=True, stdout=subprocess.DEVNULL,
        )
    return json.loads(path(params["eval"]["metrics_path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    params = load_params(__doc__)
    params_file = sys.argv[sys.argv.index("--params") + 1] if "--params" in sys.argv else ROOT / "params.yaml"

    runs = [run_pipeline(params_file) for _ in range(2)]
    ok = all(runs[0][s] == runs[1][s] for s in ("train", "test"))

    print("| Run | RMSE train | RMSE test | R² test |")
    print("|---|---|---|---|")
    for i, m in enumerate(runs, 1):
        print(f"| {i} | {m['train']['RMSE']:,.2f} | {m['test']['RMSE']:,.2f} | {m['test']['R2']:.4f} |")
    print(f"\nReproductibilité : {'OK, métriques identiques' if ok else 'ÉCHEC, métriques différentes'}")
    sys.exit(0 if ok else 1)
