"""Смысловая близость запроса и заголовка: косинус эмбеддингов двух готовых энкодеров, без дообучения."""
import numpy as np
import pandas as pd

from src.config import ENCODERS
from src.data import minus_search_mean, rank_in_search


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for name, (model, query_prefix, title_prefix) in ENCODERS.items():
        out[name] = _cosine(df, model, query_prefix, title_prefix)
        out[f"{name}_dm"] = minus_search_mean(df, out[name])
        out[f"{name}_rk"] = rank_in_search(df, out[name], ascending=False)
    return out.astype(np.float32)


def _cosine(df: pd.DataFrame, model: str, query_prefix: str, title_prefix: str, chunk: int = 500_000) -> np.ndarray:
    """Кодирует уникальные тексты и считает косинус для каждой строки."""
    query_code, queries = pd.factorize(df["query"])
    title_code, titles = pd.factorize(df["title"])
    query_vectors = _encode(model, [query_prefix + q for q in queries])
    title_vectors = _encode(model, [title_prefix + t for t in titles])
    cosine = np.empty(len(df), np.float32)
    for start in range(0, len(df), chunk):
        part = slice(start, start + chunk)
        q = query_vectors[query_code[part]].astype(np.float32)
        t = title_vectors[title_code[part]].astype(np.float32)
        cosine[part] = (q * t).sum(axis=1)
    return cosine


def _encode(model_name: str, texts: list[str], batch_size: int = 1024) -> np.ndarray:
    """Среднее по токенам с единичной нормой. Тексты идут по возрастанию длины, чтобы не гонять паддинг."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    order = np.argsort([len(text) for text in texts], kind="stable")
    vectors = np.empty((len(texts), model.config.hidden_size), np.float16)
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in rows], padding=True, truncation=True, max_length=48,
                          return_tensors="pt").to(device)
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(dtype)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        vectors[rows] = torch.nn.functional.normalize(mean.float(), dim=-1).half().cpu().numpy()
    return vectors
