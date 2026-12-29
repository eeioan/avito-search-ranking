"""Признаки. Каждый модуль отдаёт функцию build(df) -> таблица признаков с тем же индексом, что у df."""
from src.features import embeddings, listing, relations, text

BUILDERS = {
    "listing": listing.build,
    "text": text.build,
    "embeddings": embeddings.build,
    "relations": relations.build,
}
