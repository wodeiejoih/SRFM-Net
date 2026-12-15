"""Local dataset paths. Use --data_root to select a different dataset directory."""

from pathlib import Path

DATA_HOME = Path(r"D:\Deeplearning\1CDdata")
DATASETS = {
    "CDD": "CDD",
    "LEVIR": "LEVIRCD256",
    "LEVIR+": "LEVIR+CD256",
    "WHU": "WHU",
    "SYSU": "SYSU",
    "DSIFN": "DSIFN",
}


def dataset_root(name, override=None):
    if override:
        return Path(override).expanduser().resolve()
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Supply --data_root or edit data_config.py")
    return DATA_HOME / DATASETS[name]
