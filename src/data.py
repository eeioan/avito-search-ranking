"""Чтение данных и общие для признаков преобразования."""
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DENSITY_GROUPS

ID_TYPES = {"search_id": str, "item_id": str}


def load_raw(data_dir: Path) -> pd.DataFrame:
    """Склеивает train и test в одну таблицу (сначала train) и добавляет служебные колонки.

    is_test      1 для строк test, target у них равен -1
    search       номер выдачи, item: номер объявления (целые числа вместо строк, так быстрее группировать)
    density      группа выдач, внутри которой считаются связи между выдачами
    logit        логит pctr
    """
    train = pd.read_csv(data_dir / "train.csv.gz", dtype=ID_TYPES)
    test = pd.read_csv(data_dir / "test.csv.gz", dtype=ID_TYPES)
    test["target"] = -1
    df = pd.concat([train, test], ignore_index=True)
    del train, test

    df["is_test"] = (df["target"] < 0).astype(np.int8)
    for column in ["query", "title"]:
        df[column] = df[column].fillna("").str.lower()
    df["search"] = pd.factorize(df["search_id"])[0].astype(np.int32)
    df["item"] = pd.factorize(df["item_id"])[0].astype(np.int32)
    df["split_part"] = split_part(df)
    df["density"] = (df["day"] * 10 + df["split_part"]).astype(np.int32)
    pctr = df["pctr"].clip(1e-4, 1 - 1e-4)
    df["logit"] = np.log(pctr / (1 - pctr))
    return df


def split_part(df: pd.DataFrame) -> np.ndarray:
    """Номер случайной части train (0, 1, 2) или 9 для test.

    Признаки связей зависят от того, сколько выдач видно за день, а в test их втрое меньше.
    Если считать связи внутри одной трети дня train, распределения признаков в train и test совпадают.
    """
    search_ids = df["search_id"].unique()
    part = pd.Series([zlib.crc32(s.encode()) % DENSITY_GROUPS for s in search_ids], index=search_ids)
    return np.where(df["is_test"] == 1, 9, df["search_id"].map(part)).astype(np.int8)


def rank_in_search(df: pd.DataFrame, values, ascending: bool = True) -> pd.Series:
    """Ранг значения внутри выдачи, от 0 до 1."""
    return pd.Series(np.asarray(values), index=df.index).groupby(df["search"]).rank(pct=True, ascending=ascending)


def minus_search_mean(df: pd.DataFrame, values) -> pd.Series:
    """Отклонение значения от среднего по выдаче."""
    values = pd.Series(np.asarray(values), index=df.index)
    return values - values.groupby(df["search"]).transform("mean")
