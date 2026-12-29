"""Связи между выдачами. Эти признаки дали основной прирост: с 0.308 до 0.330 на дне 4.

Одно объявление за день попадает в несколько выдач, и прод-модель каждый раз ставит ему свой pctr.
Если здесь pctr заметно отличается от остальных показов, значит, модель что-то знает про этого
покупателя или он уже успел отреагировать на объявление.

Метки здесь не используются. Но в расчёт входят и более поздние показы того же дня, поэтому признаки
годятся для готовой выгрузки, а не для ранжирования в момент запроса.

Приставки в именах:
    it_, dup_  поведение объявления в других выдачах дня
    q_, qi_    то же внутри одного запроса
    d_, p_     отклонение от остальных показов: за день (d) и за весь период (p)
    u_, ui_    показы одному и тому же пользователю
    s_         агрегат по выдаче
"""
import numpy as np
import pandas as pd

from src.data import rank_in_search


def build(df: pd.DataFrame) -> pd.DataFrame:
    # Общая для всех блоков таблица без текстов: только то, что нужно для группировок.
    base = df[["search", "item", "day", "density", "split_part", "pctr", "logit", "item_age_days"]].copy()
    base["query"] = pd.factorize(df["query"])[0]
    base["title"] = pd.factorize(df["title"])[0]
    base["log_price"] = np.log1p(df["price"].clip(lower=0))
    base["user"] = guess_user(df)
    pctr = base.groupby("search")["pctr"]
    base["place"] = pctr.rank(ascending=False, method="first")
    base["place_share"] = base["place"] / pctr.transform("size")
    base["emb_e5"] = df["emb_e5"].to_numpy()

    blocks = [item_in_other_searches, pctr_deviation, repeats_for_user, time_between_shows, query_and_trend]
    out = pd.concat([block(base).astype(np.float32) for block in blocks], axis=1)
    return pd.concat([out, search_summary(base, out).astype(np.float32)], axis=1)


def guess_user(df: pd.DataFrame) -> np.ndarray:
    """Приблизительный номер пользователя, -1 если истории нет.

    Пользователь в данных анонимен, но поля его истории за день не меняются. Их сочетание почти
    однозначно указывает на человека (в пределах одной категории).
    """
    keys = ["split_part", "day", "category", "user_views_7d", "user_logcat_views_7d", "user_logcat_median_view_price_7d"]
    user = df[keys].fillna(-1).groupby(keys, sort=False).ngroup().to_numpy()
    return np.where(df["user_views_7d"] > 0, user, -1).astype(np.int32)


def item_in_other_searches(df: pd.DataFrame) -> pd.DataFrame:
    """Как часто и на каких местах объявление показывали за день."""
    out = pd.DataFrame(index=df.index)
    item = df.assign(top3=df["place"] <= 3).groupby(["density", "item"])
    out["it_cnt_day"] = item["search"].transform("size")
    out["it_mean_prk"] = item["place_share"].transform("mean")
    out["it_top3_share"] = item["top3"].transform("mean")
    out["it_mean_pctr"] = item["pctr"].transform("mean").astype(np.float32)
    out["it_pctr_vs_mean"] = df["pctr"] - out["it_mean_pctr"]
    out["it_nq_day"] = item["query"].transform("nunique")
    out["it_mean_e5"] = item["emb_e5"].transform("mean")

    whole_period = df.groupby(["split_part", "item"])
    out["it_mean_prk_split"] = whole_period["place_share"].transform("mean")
    out["it_ndays"] = whole_period["day"].transform("nunique")

    out["q_nsearch_day"] = df.groupby(["density", "query"])["search"].transform("nunique")
    out["it_q_share"] = df.groupby(["density", "query", "item"])["search"].transform("size") / out["q_nsearch_day"]

    out = out.astype(np.float32)  # иначе равные средние расходятся в последнем знаке и получают разный ранг
    for column in ["it_cnt_day", "it_mean_prk", "it_top3_share", "it_q_share", "it_nq_day", "it_mean_prk_split"]:
        out[f"{column}_rk"] = rank_in_search(df, out[column])
        out[f"{column}_rel"] = out[column] / (out[column].groupby(df["search"]).transform("max") + 1e-9)

    same_title = df.groupby(["search", "title"])
    out["dup_title_cnt"] = same_title["item"].transform("size")
    out["dup_price_rk"] = same_title["log_price"].rank(pct=True)
    return out


def minus_other_shows(values: pd.Series, keys: list) -> pd.Series:
    """Значение минус среднее по остальным показам той же группы. NaN, если показ один."""
    group = values.groupby(keys)
    count = group.transform("size")
    others = (group.transform("sum") - values) / (count - 1)
    return values - others.where(count > 1)


def pctr_deviation(df: pd.DataFrame) -> pd.DataFrame:
    """Насколько pctr, место и близость к запросу отличаются от других показов объявления."""
    out = pd.DataFrame(index=df.index)
    in_search = df.groupby("search")
    pctr_spread = in_search["pctr"].transform("std").fillna(0) + 1e-3
    logit_spread = in_search["logit"].transform("std").fillna(0) + 1e-2

    for tag, scope in {"d": "density", "p": "split_part"}.items():
        keys = [df[scope], df["item"]]
        for name, column in {"pctr": "pctr", "lg": "logit", "prk": "place_share", "e5": "emb_e5"}.items():
            out[f"{tag}_loo_{name}"] = minus_other_shows(df[column], keys)
        # Нормировка на разброс внутри выдачи: масштаб pctr меняется от дня к дню.
        out[f"{tag}_loo_pctr_n"] = out[f"{tag}_loo_pctr"] / pctr_spread
        out[f"{tag}_loo_lg_n"] = out[f"{tag}_loo_lg"] / logit_spread
        out[f"{tag}_abs_lg_n"] = out[f"{tag}_loo_lg_n"].abs()
        logit = df["logit"].groupby(keys)
        out[f"{tag}_pctr_std"] = logit.transform("std")
        out[f"{tag}_lg_max_dev"] = df["logit"] - logit.transform("max")
        out[f"{tag}_lg_min_dev"] = df["logit"] - logit.transform("min")
        out[f"{tag}_n"] = logit.transform("size")

    for column in ["d_loo_lg", "p_loo_lg", "d_abs_lg_n"]:
        out[f"{column}_rk"] = rank_in_search(df, out[column].astype(np.float32))
    return out


def repeats_for_user(df: pd.DataFrame) -> pd.DataFrame:
    """То же отклонение, но только среди показов одному пользователю."""
    known = df["user"] >= 0
    keys = [df["user"], df["item"]]
    shows = df.groupby(keys)["logit"].transform("size")
    searches = df.groupby("user")["search"].transform("nunique")

    out = pd.DataFrame(index=df.index)
    out["u_loo_lg"] = minus_other_shows(df["logit"], keys).where(known)
    out["u_loo_prk"] = minus_other_shows(df["place_share"], keys).where(known)
    out["u_item_n"] = shows.where(known)
    out["u_lg_max_dev"] = (df["logit"] - df["logit"].groupby(keys).transform("max")).where(known & (shows > 1))
    out["u_nsearch"] = searches.where(known)
    out["u_item_share"] = (shows / searches).where(known)
    out["u_item_n_rk"] = rank_in_search(df, out["u_item_n"])
    return out


def neighbour_shows(df: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Упорядочивает показы объявления по времени внутри группы keys.

    item_age_days записан с точностью до секунд, поэтому разница возрастов одного объявления в двух
    выдачах и есть время между показами. Второе значение: True, если строка i+1 продолжает строку i.
    """
    ordered = df.sort_values(keys + ["item", "item_age_days"])
    ids = ordered[keys + ["item"]].to_numpy()
    return ordered, (ids[1:] == ids[:-1]).all(axis=1)


def time_between_shows(df: pd.DataFrame) -> pd.DataFrame:
    """Через сколько часов тот же пользователь снова увидел объявление и сколько до этого прошло."""
    ordered, linked = neighbour_shows(df[df["user"] >= 0], ["user"])
    hours = ordered["item_age_days"].to_numpy() * 24
    gap = np.where(linked, np.diff(hours), np.nan)
    shows = pd.DataFrame(index=ordered.index)
    shows["ui_prev_gap_h"] = np.r_[np.nan, gap]
    shows["ui_next_gap_h"] = np.r_[gap, np.nan]
    shows["ui_show_idx"] = ordered.groupby(["user", "item"]).cumcount() + 1

    out = shows.reindex(df.index)
    out["ui_has_next"] = out["ui_next_gap_h"].notna()
    out["ui_has_prev"] = out["ui_prev_gap_h"].notna()
    for name in ["next", "prev"]:
        gaps = out[f"ui_{name}_gap_h"].groupby(df["search"])
        known = df["user"] >= 0
        out[f"s_{name}_gap"] = gaps.transform("median").where(known)
        out[f"s_n_{name}"] = gaps.transform("count").where(known)
    # Какая часть выдачи повторится у пользователя и выделяется ли на этом фоне само объявление.
    out["s_share_next"] = out["s_n_next"] / df.groupby("search")["item"].transform("size")
    out["ui_next_vs_s"] = out["ui_has_next"] - out["s_share_next"]
    return out


def query_and_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Отклонение pctr среди показов по тому же запросу и движение pctr объявления в течение дня."""
    keys = [df["density"], df["query"], df["item"]]
    ordered, linked = neighbour_shows(df, ["density"])
    logit, hours = ordered["logit"].to_numpy(), ordered["item_age_days"].to_numpy() * 24
    step = np.where(linked, np.diff(logit), np.nan)
    gap = np.where(linked, np.diff(hours), np.nan)
    item = ordered.groupby(["density", "item"])["logit"]

    trend = pd.DataFrame(index=ordered.index)
    trend["it_prev_dlg"] = np.r_[np.nan, step]
    trend["it_next_dlg"] = np.r_[-step, np.nan]
    trend["it_prev_gap"] = np.r_[np.nan, gap]
    trend["it_next_gap"] = np.r_[gap, np.nan]
    trend["it_show_ord"] = (item.cumcount() + 1) / item.transform("size")
    trend["it_lg_trend"] = item.transform("last") - item.transform("first")

    out = trend.reindex(df.index)
    out["qi_loo_lg"] = minus_other_shows(df["logit"], keys)
    out["qi_n"] = df["logit"].groupby(keys).transform("size")
    return out


def search_summary(df: pd.DataFrame, relations: pd.DataFrame) -> pd.DataFrame:
    """Насколько вся выдача отклонилась от обычных показов своих объявлений."""
    out = pd.DataFrame(index=df.index)
    for column in ["d_loo_lg", "d_abs_lg_n"]:
        values = relations[column].groupby(df["search"])
        out[f"s_mean_{column}"] = values.transform("mean")
        out[f"s_max_{column}"] = values.transform("max")
    out["s_n_dev"] = (relations["d_abs_lg_n"] > 0.5).groupby(df["search"]).transform("sum")
    out["d_loo_lg_vs_s"] = relations["d_loo_lg"] - out["s_mean_d_loo_lg"]
    return out
