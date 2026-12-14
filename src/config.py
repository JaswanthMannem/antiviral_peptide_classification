from pathlib import Path
import tomllib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = PROJECT_ROOT / "pyproject.toml"


def load_config() -> dict:
    with open(PYPROJECT_PATH, "rb") as f:
        data = tomllib.load(f)
    cfg = data["tool"]["avp"]
    paths = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return {"paths": paths, "files": cfg["files"]}