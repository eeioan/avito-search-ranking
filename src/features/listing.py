"""Признаки самого объявления: pctr, цена, возраст, история пользователя, всё относительно выдачи.

Суффиксы: _rk  ранг внутри выдачи, _dm  отклонение от среднего по выдаче.

Сырая история пользователя (user_views_7d, user_logcat_views_7d, часы с последнего просмотра) в модель
не идёт: в test она заморожена на начало периода и расходится с train.
"""
import numpy as np
import pandas as pd

from src.data import minus_search_mean, rank_in_search

RAW = [
    "pctr", "price", "item_age_days", "category", "location_id", "user_item_views_7d",
    "user_logcat_view_share_7d", "user_logcat_median_view_price_7d", "price_vs_user_logcat_median_7d",
]
RELATIVE = ["pctr", "log_price", "item_age_days", "user_item_views_7d", "price_vs_user_logcat_median_7d"]


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = df[RAW].copy()
    out["log_price"] = np.log1p(df["price"].clip(lower=0))
    out["n_in_search"] = df.groupby("search")["item"].transform("size")
    for column in RELATIVE:
        out[f"{column}_rk"] = rank_in_search(df, out[column], ascending=False)
        out[f"{column}_dm"] = minus_search_mean(df, out[column])
    _add_pctr(df, out)
    _add_price(df, out)
    _add_location(df, out)
    _add_user_history(df, out)
    return out.astype(np.float32)


def _add_pctr(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Где стоит pctr объявления относительно соседей по выдаче."""
    pctr = df.groupby("search")["pctr"]
    logit = df.groupby("search")["logit"]
    place = pctr.rank(ascending=False, method="first")

    out["pctr_dmax"] = df["pctr"] / pctr.transform("max")
    out["pctr_z"] = (df["pctr"] - pctr.transform("mean")) / (pctr.transform("std") + 1e-6)
    out["pctr_std_s"] = pctr.transform("std")
    out["pctr_rank_abs"] = place
    out["pctr_invrank"] = 1 / place
    out["pctr_logit"] = df["logit"]
    out["pctr_logit_z"] = (df["logit"] - logit.transform("mean")) / (logit.transform("std") + 1e-6)

    # Разрыв до k-го по pctr объявления выдачи (NaN, если в выдаче меньше k объявлений).
    for k in [1, 3, 5, 10]:
        kth = df["pctr"].where(place == k).groupby(df["search"]).transform("max")
        out[f"pctr_gap{k}"] = df["pctr"] - kth

    # Доля объявления в softmax по логитам pctr с разной температурой.
    for temperature in [0.5, 1, 2]:
        weight = np.exp((df["logit"] - logit.transform("max")) / temperature)
        out[f"pctr_sm{temperature}"] = weight / weight.groupby(df["search"]).transform("sum")


def _add_price(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Цена относительно выдачи и рынка, плюс то, как она записана: круглая, с девяткой на конце."""
    out["price_med_ratio"] = out["log_price"] - out["log_price"].groupby(df["search"]).transform("median")

    # Отклонение от медианы лог-цены по train: в категории, в категории и городе, по запросу.
    train_price = out["log_price"].where(df["is_test"] == 0)
    for name, keys in {"cat": ["category"], "catloc": ["category", "location_id"], "q": ["query"]}.items():
        out[f"pdev_{name}"] = out["log_price"] - train_price.groupby([df[k] for k in keys]).transform("median")

    price = df["price"].astype(np.int64)
    digits = price.astype(str)
    for step in [100, 1000, 5000]:
        out[f"p_r{step}"] = price % step == 0
    out["p_end9"] = digits.str.endswith("9")
    out["p_end90"] = digits.str.endswith(("90", "99"))
    out["p_nsig"] = digits.str.rstrip("0").str.len()
    out["p_le1"] = price <= 1


def _add_location(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Насколько город объявления типичен для выдачи."""
    same_location = df.groupby(["search", "location_id"])["item"].transform("size")
    out["loc_share"] = same_location / out["n_in_search"]
    out["n_loc"] = df.groupby("search")["location_id"].transform("nunique")


def _add_user_history(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """История пользователя в виде долей и рангов: они почти не зависят от того, когда историю заморозили."""
    out["uiv_share"] = df["user_item_views_7d"] / df["user_views_7d"].clip(lower=1)
    out["uiv_share_lc"] = df["user_item_views_7d"] / df["user_logcat_views_7d"].clip(lower=1)
    out["uiv_rk"] = rank_in_search(df, df["user_item_views_7d"], ascending=False)
    out["hours_diff"] = df["user_item_hours_since_view"] - df["user_logcat_hours_since_view"]
    out["abs_pvm"] = df["price_vs_user_logcat_median_7d"].abs()
    out["abs_pvm_rk"] = rank_in_search(df, out["abs_pvm"])
