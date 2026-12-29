"""Пути, модели и веса дней: всё, что можно менять, не трогая остальной код."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"      # файлы организаторов
CACHE_DIR = ROOT / "cache"    # посчитанные признаки и прогнозы моделей
OUTPUT_DIR = ROOT / "output"  # submission.csv и submission-top10.txt

# Служебные колонки: в модель не идут.
SERVICE_COLUMNS = ["search_id", "item_id", "day", "is_test", "target"]

# Выдачи каждого дня train делятся на столько групп, чтобы их плотность совпала с test
# (в test выдач на день примерно в 3.3 раза меньше).
DENSITY_GROUPS = 3

# Дни 3 и 4 ближе всего к test по поведению pctr, поэтому весят больше.
DAY_WEIGHTS = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.3, 4: 2.0}

# Энкодеры для косинуса "запрос - заголовок": модель, приставка к запросу, приставка к заголовку.
ENCODERS = {
    "emb_e5": ("intfloat/multilingual-e5-small", "query: ", "passage: "),
    "emb_tiny": ("cointegrated/rubert-tiny2", "", ""),
}

CATBOOST_COMMON = dict(depth=8, l2_leaf_reg=10, task_type="GPU", verbose=0)
YETIRANK = dict(loss_function="YetiRank", iterations=4000, learning_rate=0.05)
QUERY_SOFTMAX = dict(loss_function="QuerySoftMax", iterations=1000, learning_rate=0.03)

# Имя модели: (параметры, вес в бленде). Веса в сумме дают 1.
MODELS = {
    "yetirank_0": (dict(YETIRANK, random_seed=0), 0.25),
    "yetirank_1": (dict(YETIRANK, random_seed=1), 0.25),
    "yetirank_2": (dict(YETIRANK, random_seed=2), 0.25),
    "softmax_0": (dict(QUERY_SOFTMAX, random_seed=0), 0.25),
}
