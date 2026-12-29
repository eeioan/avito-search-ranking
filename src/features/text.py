"""Насколько заголовок объявления отвечает запросу: пересечение слов, чисел, символьных n-грамм, BM25.

Слова сравниваются по "основам" (первые 5 букв). Это грубее морфологии, зато быстро и без словарей.
"""
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from src.data import minus_search_mean, rank_in_search

WORD = re.compile(r"[a-zа-яё0-9]+")
LATIN = re.compile(r"[a-z]+")
UNKNOWN_IDF = 10  # для слов запроса, которых нет ни в одном заголовке

PAIR_COLUMNS = [
    "q_cov",         # доля основ запроса, найденных в заголовке
    "q_jac",         # пересечение основ / объединение
    "q_cov_full",    # то же покрытие, но по целым словам
    "q_ntok",        # число разных основ в запросе
    "t_ntok",        # и в заголовке
    "q_substr",      # запрос целиком входит в заголовок
    "fm_pos",        # на каком слове заголовка первое совпадение (-1, если нет)
    "fm_rel",        # то же, делённое на длину заголовка (1.5, если нет)
    "t_extra",       # сколько слов заголовка не из запроса
    "num_match",     # доля чисел запроса, найденных в заголовке (-1, если чисел нет)
    "num_conflict",  # числа есть и там, и там, но ни одно не совпало
    "lat_match",     # доля латинских слов запроса, найденных в заголовке (-1, если их нет)
    "idf_recall",    # покрытие запроса с весами IDF
    "idf_prec",      # доля "веса" заголовка, которая пришлась на запрос
    "q_nnum",        # число чисел в запросе
]


def build(df: pd.DataFrame) -> pd.DataFrame:
    titles = {t: _stems(t) for t in df["title"].unique()}
    queries = {q: _stems(q) for q in df["query"].unique()}
    pairs = df[["query", "title"]].drop_duplicates().reset_index(drop=True)
    pairs[PAIR_COLUMNS] = _match_pairs(pairs, queries, titles)
    pairs["q_char_cos"] = _char_cosine(pairs)
    columns = PAIR_COLUMNS + ["q_char_cos"]

    out = df[["query", "title"]].merge(pairs, on=["query", "title"], how="left")[columns]
    out.index = df.index
    out["t_len"] = df["title"].str.len()
    out["q_len"] = df["query"].str.len()
    out["t_hidden"] = df["title"].str.contains("[скрыто]", regex=False)
    out["t_digits"] = df["title"].str.count(r"\d")
    out["title_dup_s"] = df.groupby(["search", "title"])["item"].transform("size")

    for column in ["q_cov", "q_char_cos", "q_jac"]:
        out[f"{column}_rk"] = rank_in_search(df, out[column], ascending=False)
        out[f"{column}_dm"] = minus_search_mean(df, out[column])
    out["q_cov_max"] = out["q_cov"].groupby(df["search"]).transform("max")
    for column in ["fm_rel", "idf_recall", "t_extra"]:
        out[f"{column}_rk"] = rank_in_search(df, out[column])

    out["bm25"] = _bm25_in_search(df, queries, titles)
    out["bm25_rk"] = rank_in_search(df, out["bm25"], ascending=False)
    out["bm25_norm"] = out["bm25"] / (out["bm25"].groupby(df["search"]).transform("max") + 1e-6)
    return out.astype(np.float32)


def _words(text: str) -> list[str]:
    return WORD.findall(text.replace("ё", "е"))


def _stems(text: str) -> list[str]:
    return [word[:5] for word in _words(text)]


def _match_pairs(pairs: pd.DataFrame, queries: dict, titles: dict) -> np.ndarray:
    """Признаки PAIR_COLUMNS для каждой уникальной пары "запрос - заголовок"."""
    frequency = Counter()
    for stems in titles.values():
        frequency.update(set(stems))
    idf = {stem: math.log(1 + len(titles) / n) for stem, n in frequency.items()}

    def weight(stems: set) -> float:
        return sum(idf.get(stem, UNKNOWN_IDF) for stem in stems)

    result = np.zeros((len(pairs), len(PAIR_COLUMNS)), np.float32)
    for i, (query, title) in enumerate(zip(pairs["query"], pairs["title"])):
        q_stems, t_list = set(queries[query]), titles[title]
        t_stems = set(t_list)
        common = q_stems & t_stems
        q_words, t_words = _words(query), _words(title)
        q_full, t_full = set(WORD.findall(query)), set(WORD.findall(title))
        q_numbers = {w for w in q_words if w.isdecimal()}
        t_numbers = {w for w in t_words if w.isdecimal()}
        q_latin = {w for w in q_words if LATIN.fullmatch(w)}
        t_latin = {w[:5] for w in t_words if LATIN.fullmatch(w)}
        first = next((j for j, stem in enumerate(t_list) if stem in q_stems), -1)
        q_weight, t_weight, common_weight = weight(q_stems), weight(t_stems), weight(common)

        result[i] = [
            len(common) / len(q_stems) if q_stems else 0,
            len(common) / len(q_stems | t_stems) if q_stems | t_stems else 0,
            len(q_full & t_full) / len(q_full) if q_full else 0,
            len(q_stems),
            len(t_stems),
            query in title,
            first,
            first / len(t_list) if first >= 0 else 1.5,
            sum(stem not in q_stems for stem in t_list),
            len(q_numbers & t_numbers) / len(q_numbers) if q_numbers else -1,
            bool(q_numbers) and bool(t_numbers) and not (q_numbers & t_numbers),
            len({w[:5] for w in q_latin} & t_latin) / len(q_latin) if q_latin else -1,
            common_weight / q_weight if q_weight > 0 else 0,
            common_weight / t_weight if t_weight > 0 else 0,
            len(q_numbers),
        ]
    return result


def _char_cosine(pairs: pd.DataFrame) -> np.ndarray:
    """Косинус по символьным 3- и 4-граммам: ловит опечатки и разные формы слова."""
    vectorizer = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 4), n_features=2**20,
                                   alternate_sign=False, norm=None)
    query = normalize(vectorizer.transform(pairs["query"]))
    title = normalize(vectorizer.transform(pairs["title"]))
    return np.asarray(query.multiply(title).sum(axis=1)).ravel().astype(np.float32)


def _bm25_in_search(df: pd.DataFrame, queries: dict, titles: dict, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """BM25, где корпус документов - заголовки той же выдачи: слово, которое есть у всех, ничего не весит."""
    score = np.zeros(len(df), np.float32)
    query_of, title_of = df["query"].to_numpy(), df["title"].to_numpy()
    for rows in df.groupby("search").indices.values():
        docs = [titles[title_of[i]] for i in rows]
        n_docs = len(docs)
        mean_length = sum(map(len, docs)) / n_docs or 1
        doc_frequency = Counter()
        for doc in docs:
            doc_frequency.update(set(doc))
        query = set(queries[query_of[rows[0]]])
        for i, doc in zip(rows, docs):
            counts = Counter(doc)
            total = 0.0
            for stem in query & counts.keys():
                idf = math.log(1 + (n_docs - doc_frequency[stem] + 0.5) / (doc_frequency[stem] + 0.5))
                tf = counts[stem]
                total += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(doc) / mean_length))
            score[i] = total
    return score
