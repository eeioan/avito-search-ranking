"""submission.csv, упаковка для Stepik и проверка того, что получилось."""
import base64
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, OUTPUT_DIR, ROOT
from src.data import ID_TYPES
from src.metric import CUTOFF

SUBMITTED = ROOT / "submissions" / "3" / "submission-top10.txt"  # ответ, который отправлен на Stepik


def make_submission(data_dir: Path) -> None:
    """Пишет submission.csv в порядке шаблона и упаковывает его скриптом организаторов."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    csv, packed = OUTPUT_DIR / "submission.csv", OUTPUT_DIR / "submission-top10.txt"
    keys = ["search_id", "item_id"]
    template = pd.read_csv(data_dir / "sample_submission.csv", dtype=ID_TYPES)[keys]
    scores = pd.read_parquet(CACHE_DIR / "test_scores.parquet", columns=[*keys, "score"])
    submission = template.merge(scores, on=keys, how="left", validate="one_to_one")
    if not np.isfinite(submission["score"]).all():
        raise ValueError("Не для всех пар из шаблона есть скор")
    submission.to_csv(csv, index=False)

    packed.unlink(missing_ok=True)  # упаковщик не перезаписывает файлы
    subprocess.run([sys.executable, data_dir / "pack_submission.py", csv,
                    "--candidates", data_dir / "test.csv.gz", "--output", packed], check=True)
    check(submission, packed)


def unpack(path: Path) -> np.ndarray:
    """Номера объявлений из топ-10 всех выдач подряд (номер в списке item_id выдачи по алфавиту)."""
    encoded = path.read_text(encoding="ascii").splitlines()[2]
    return np.frombuffer(zlib.decompress(base64.b64decode(encoded)), dtype="u1")


def check(submission: pd.DataFrame, packed: Path) -> None:
    """Сверяет упакованный топ-10 с submission.csv и сравнивает его с отправленным ответом."""
    ordered = submission.sort_values(["search_id", "item_id"])
    ordered["position"] = ordered.groupby("search_id").cumcount()
    ranked = ordered.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    top = ranked[ranked.groupby("search_id").cumcount() < CUTOFF]
    if not np.array_equal(top["position"].to_numpy(), unpack(packed)):
        raise ValueError("Упакованный топ-10 не совпадает с submission.csv")

    search = top["search_id"].to_numpy()
    ours, sent = (set(zip(search, positions)) for positions in (unpack(packed), unpack(SUBMITTED)))
    print(f"Ответ готов: {packed}")
    print(f"Топ-10 совпадает с отправленным на {len(ours & sent) / len(sent):.1%}")
