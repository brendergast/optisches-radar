from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    """Lädt config.local.yaml (falls vorhanden, nicht in git) sonst config.yaml."""
    if path is None:
        local = ROOT / "config.local.yaml"
        path = local if local.exists() else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
