"""NDCG@10 в точности как в задании."""
import numpy as np
import pandas as pd

CUTOFF = 10


def _dcg(ranked: pd.DataFrame) -> pd.Series:
    """DCG@10 каждой выдачи. Строки уже стоят в нужном порядке."""
    position = ranked.groupby("search_id", sort=False).cumcount()
    top = ranked[position < CUTOFF]
    gain = top["target"] / np.log2(position[position < CUTOFF] + 2)
    return gain.groupby(top["search_id"], sort=False).sum()


def ndcg10(frame: pd.DataFrame, score: str = "score") -> float:
    """Средний NDCG@10 по выдачам, где есть хотя бы одно открытие или контакт.

    Нужны колонки search_id, item_id, target и колонка со скором.
    При равных скорах выше стоит объявление с лексикографически меньшим item_id.
    """
    by_score = frame.sort_values(["search_id", score, "item_id"], ascending=[True, False, True])
    by_target = frame.sort_values(["search_id", "target"], ascending=[True, False])
    ideal = _dcg(by_target)
    ideal = ideal[ideal > 0]
    return float((_dcg(by_score).reindex(ideal.index) / ideal).mean())
