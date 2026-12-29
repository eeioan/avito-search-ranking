"""Обучение моделей, бленд и проверка на отложенном дне."""
import time

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, CATBOOST_COMMON, DAY_WEIGHTS, MODELS
from src.dataset import has_action, load_rows
from src.metric import ndcg10


def fit_predict(train: pd.DataFrame, target_rows: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Обучает все модели из config.MODELS и возвращает их скоры для target_rows, по колонке на модель."""
    from catboost import CatBoostRanker, Pool

    pool = Pool(train[features], train["target"], group_id=train["search_id"],
                group_weight=train["day"].map(DAY_WEIGHTS).to_numpy())
    scores = target_rows[["search_id", "item_id"]].copy()
    for name, (params, _) in MODELS.items():
        start = time.time()
        model = CatBoostRanker(**CATBOOST_COMMON, **params)
        model.fit(pool)
        scores[name] = model.predict(target_rows[features])
        print(f"{name}: {time.time() - start:.0f} с", flush=True)
    return scores


def blend(scores: pd.DataFrame) -> np.ndarray:
    """Взвешенная сумма z-оценок внутри выдачи: у моделей разный масштаб скоров, складывать напрямую нельзя."""
    total = np.zeros(len(scores))
    for name, (_, weight) in MODELS.items():
        group = scores.groupby("search_id")[name]
        z = (scores[name] - group.transform("mean")) / (group.transform("std") + 1e-9)
        total += weight * z.fillna(0).to_numpy()
    return total


def validate(day: int) -> None:
    """Обучает на остальных четырёх днях train и считает NDCG@10 на дне day."""
    table, features = load_rows(lambda keys: (keys["is_test"] == 0) & has_action(keys))
    held_out = table[table["day"] == day].reset_index(drop=True)
    scores = fit_predict(table[table["day"] != day], held_out, features)
    scores["blend"] = blend(scores)
    scores["pctr"] = held_out["pctr"]
    scores["target"] = held_out["target"]
    print(f"\nNDCG@10 на дне {day}")
    for name in ["pctr", *MODELS, "blend"]:
        print(f"  {name:12s} {ndcg10(scores, name):.4f}")


def train_and_predict() -> pd.DataFrame:
    """Обучает на всех пяти днях и сохраняет скоры моделей для test."""
    table, features = load_rows(lambda keys: (keys["is_test"] == 1) | has_action(keys))
    print(f"Признаков: {len(features)}", flush=True)
    is_test = table["is_test"] == 1
    scores = fit_predict(table[~is_test], table[is_test].reset_index(drop=True), features)
    scores["score"] = blend(scores)
    scores.to_parquet(CACHE_DIR / "test_scores.parquet")
    return scores
