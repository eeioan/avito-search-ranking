"""Готовит текст ответа для Stepik под скачанный «индивидуальный набор данных».

python stepik_answer.py <скачанный файл> [--clip]

Если набор совпадает с нашим test.csv.gz (тот же отпечаток), берёт готовый attempts/3/submission-top10.txt.
Если это подмножество теста, отбирает скоры попытки 3 для его пар и упаковывает их заново.
С --clip кладёт ответ в буфер обмена, чтобы сразу вставить в поле.
"""
import sys, subprocess, importlib.util
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'DS Bootcamp Classic ML + LLM 27w1'
READY = HERE.parent / 'attempts' / '3' / 'submission-top10.txt'
SUB = HERE.parent / 'attempts' / '3' / 'submission.csv'
KEY = ['search_id', 'item_id']

spec = importlib.util.spec_from_file_location('pack', DATA / 'pack_submission.py')
pack = importlib.util.module_from_spec(spec); spec.loader.exec_module(pack)

src = Path(sys.argv[1]); clip = '--clip' in sys.argv
types = {k: 'string' for k in KEY}
try:
    cand = pd.read_csv(src, usecols=KEY, dtype=types, keep_default_na=False)
except Exception as e:
    sys.exit(f'Не смог прочитать {src} как CSV с search_id,item_id: {e}')
print(f'В наборе {len(cand):,} пар, {cand.search_id.nunique():,} выдач')

fp = pack.test_fingerprint(cand.sort_values(KEY))
ready_fp = READY.read_text(encoding='ascii').splitlines()[1]
if fp == ready_fp:
    text = READY.read_text(encoding='ascii')
    print('Набор совпадает с нашим тестом, ответ:', READY)
else:
    sub = pd.read_csv(SUB, dtype=types, keep_default_na=False, float_precision='round_trip')
    m = cand.merge(sub, on=KEY, how='left')
    miss = m.score.isna().sum()
    if miss:
        sys.exit(f'Набор другой: {miss:,} пар из {len(m):,} нет в нашем тесте. Нужно пересчитывать модель.')
    text = pack.pack_submission(pack.align_predictions(cand, m))
    out = HERE / 'stepik_answer.txt'; out.write_text(text, encoding='ascii')
    print('Набор является подмножеством теста, ответ упакован заново:', out)
print(f'Отпечаток {text.splitlines()[1][:12]}…, {len(text):,} байт')
if clip:
    subprocess.run(['clip'], input=text.encode('ascii'), check=True)
    print('Ответ в буфере обмена: вставь его в поле Ctrl+V')
