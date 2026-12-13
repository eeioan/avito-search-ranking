# Ранжирование объявлений в поиске Avito

Тестовое задание DS Bootcamp (Classic ML + LLM), задание 2. Внутри каждой выдачи нужно упорядочить объявления так, чтобы объявления с откликом и контактом оказались выше. Метрика: NDCG@10, у отклика вес 1, у контакта 3.

На валидации (обучение на четырёх днях, проверка на пятом) итоговое решение даёт 0.3314 на дне 4 и 0.3232 на дне 3. Сортировка по pctr даёт 0.264 и 0.262. Подробности, все проверенные гипотезы и что из них не сработало описаны в [REPORT.md](REPORT.md).

## Структура

- `REPORT.md`: отчёт.
- `attempts/1-3/`: упакованные сабмиты (`submission-top10.txt`) и заметки к каждой попытке. Итоговая попытка 3.
- `work/`: код.

Данных курса в репозитории нет. Положите `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py` в папку `DS Bootcamp Classic ML + LLM 27w1/` рядом с `work/`.

## Как воспроизвести

Все команды запускаются из `work/`. Нужны pandas, pyarrow, numpy, scikit-learn и catboost с поддержкой GPU, а для эмбеддингов ещё torch с CUDA и transformers. Памяти нужно около 15 ГБ.

```
python to_parquet.py
python feats.py
python emb.py cointegrated/rubert-tiny2 tiny
python emb.py intfloat/multilingual-e5-small e5 "query: " "passage: "
python feats2.py
python feats4.py
python feats5.py
python feats6.py
python feats7.py
python feats8.py
python exp.py 4 cfg_final
python exp.py 3 cfg_final
python final.py cfg_final v2/final3.pq
python make_sub3.py
python "../DS Bootcamp Classic ML + LLM 27w1/pack_submission.py" submission.csv --candidates "../DS Bootcamp Classic ML + LLM 27w1/test.csv.gz" --output submission-top10.txt
```

`exp.py` печатает NDCG@10 на выбранном дне валидации, `final.py` обучает модели на всех днях и предсказывает тест, `make_sub3.py` собирает бленд из трёх YetiRank и QuerySoftMax.

Загрузчик `load2.py` переписан после попытки 3, чтобы расходовать меньше памяти. Порядок колонок в нём поменялся, поэтому повторное обучение даёт близкий, но не побитово тот же результат.

Остальные скрипты относятся к проверенным гипотезам, которые не вошли в решение: target encoding (`feats3.py`, `te.py`), Ridge на TF-IDF (`ridge.py`), кросс-энкодер (`ce.py`), направление изменения pctr (`feats9.py`), LightGBM и каскад (`m2.py`, `stage2.py`).
