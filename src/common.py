"""Chargement de params.yaml, partagé par les scripts du pipeline."""
import argparse
from pathlib import Path

import yaml

# Racine du dépôt (src/ est un niveau en dessous)
ROOT = Path(__file__).resolve().parents[1]


def load_params(description: str = "") -> dict:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--params", type=Path, default=ROOT / "params.yaml")
    args = parser.parse_args()
    with open(args.params, encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(p: str) -> Path:
    """Chemin de params.yaml, relatif à la racine du dépôt."""
    return ROOT / p