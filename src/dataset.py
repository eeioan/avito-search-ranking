"""Считает признаки, хранит их в cache/ и собирает из них таблицу для обучения."""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, SERVICE_COLUMNS
from src.data import load_raw


def build_features(data_dir: Path) -> None:
    """Считает все группы признаков и сохраняет каждую в свой parquet."""
    from src.features import BUILDERS

    CACHE_DIR.mkdir(exist_ok=True)
    df = load_raw(data_dir)
    df[SERVICE_COLUMNS].to_parquet(CACHE_DIR / "keys.parquet")
    for name, build in BUILDERS.items():
        start, path = time.time(), CACHE_DIR / f"{name}.parquet"
        if path.exists():
            print(f"{name}: беру готовые из {path.name}", flush=True)
            features = pd.read_parquet(path) if name == "embeddings" else None
        else:
            features = build(df)
            features.to_parquet(path)
            print(f"{name}: {features.shape[1]} признаков, {time.time() - start:.0f} с", flush=True)
        if name == "embeddings":  # нужен признакам связей
            df["emb_e5"] = features["emb_e5"].to_numpy()
        del features


def load_rows(mask) -> tuple[pd.DataFrame, list[str]]:
    """Собирает признаки только для нужных строк.

    mask: функция, которая по таблице keys (search_id, item_id, day, is_test, target) отдаёт маску строк.
    Строки идут по search_id: CatBoost требует, чтобы выдача лежала подряд.
    """
    from src.features import BUILDERS

    keys = pd.read_parquet(CACHE_DIR / "keys.parquet")
    rows = np.flatnonzero(mask(keys))
    rows = rows[np.argsort(keys["search_id"].to_numpy()[rows], kind="stable")]
    parts = [keys.iloc[rows].reset_index(drop=True)]
    for name in BUILDERS:
        parts.append(pd.read_parquet(CACHE_DIR / f"{name}.parquet").iloc[rows].reset_index(drop=True))
    table = pd.concat(parts, axis=1)
    return table, [column for column in table.columns if column not in SERVICE_COLUMNS]


def has_action(keys: pd.DataFrame) -> pd.Series:
    """Выдачи, где было хотя бы одно действие. На остальных NDCG не определён, учиться не на чем."""
    return keys.groupby("search_id")["target"].transform("max") > 0
