# Ранжирование объявлений в поиске Avito

Решение тестового задания DS Bootcamp (Classic ML + LLM), задание 2.

Автор: Чумаков Иван  
Телефон: +7 981 972-65-55  
Почта: 1ivan.chumakov@gmail.com  
Telegram: [@eeioan](https://t.me/eeioan)

## Результат

NDCG@10 на закрытом тесте Stepik: **0.32560** (10466 выдач). Для сравнения, сортировка по `pctr` на валидации даёт 0.263.

Модель: CatBoost YetiRank и QuerySoftMax на GPU. Главный прирост дали признаки связей между выдачами: как отличается `pctr` объявления в этой выдаче от его же `pctr` в других показах того же дня, того же пользователя и того же запроса. Подробности, все проверенные гипотезы и то, что не сработало, описаны в [REPORT.md](REPORT.md).

## Где что лежит

| Что просят | Файлы |
|---|---|
| Код обучения модели | [work/final.py](work/final.py) обучает итоговые модели на всех днях train и предсказывает test. Набор моделей и признаков задан в [work/cfg_final.py](work/cfg_final.py), загрузка признаков в [work/load2.py](work/load2.py), признаки считают `work/feats*.py` и `work/emb.py`. |
| Код формирования файла с прогнозами | [work/make_sub3.py](work/make_sub3.py) смешивает модели и пишет `submission.csv`, затем его упаковывает `pack_submission.py` из данных курса. |
| Проверка на валидации | [work/exp.py](work/exp.py) обучает на четырёх днях train и считает NDCG@10 на пятом, метрика в [work/common.py](work/common.py). |
| Отправленный ответ | [attempts/3/submission-top10.txt](attempts/3/submission-top10.txt) |

## Запуск

Нужны Python 3.10, видеокарта NVIDIA с CUDA (решение получено на RTX 4070 8 ГБ) и около 15 ГБ оперативной памяти.

```
pip install -r requirements.txt
```

Данных курса в репозитории нет. Положите `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py` в папку `DS Bootcamp Classic ML + LLM 27w1/` рядом с `work/`. Все команды ниже выполняются из папки `work/`.

1. Признаки. Каждый скрипт пишет свой `.pq` файл в `work/`.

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
```

2. Обучение и прогноз на test. Три YetiRank с разными сидами и один QuerySoftMax.

```
mkdir v2
python final.py cfg_final v2/final3.pq
```

3. Файл с прогнозами и упаковка для Stepik.

```
python make_sub3.py v2/final3.pq submission.csv
python "../DS Bootcamp Classic ML + LLM 27w1/pack_submission.py" submission.csv --candidates "../DS Bootcamp Classic ML + LLM 27w1/test.csv.gz" --output submission-top10.txt
```

4. Проверка на валидации, по желанию. Печатает NDCG@10 каждой модели на дне 4 и на дне 3.

```
python exp.py 4 cfg_final
python exp.py 3 cfg_final
```

Шаги 2 и 3 на RTX 4070 занимают около 8 минут. Перед публикацией я заново прогнал их на готовых признаках. Порядок внутри выдач совпал с отправленным ответом на 0.998 по Спирмену, а топ-10 совпал на 98%. Полностью он не совпадает, потому что обучение CatBoost на GPU не детерминировано. Между моделями с разными сидами корреляция ещё ниже, 0.996.

## Структура

```
REPORT.md          отчёт: данные, валидация, признаки, что сработало и что нет
requirements.txt
attempts/1-3/      отправленные варианты с заметками, итоговый третий
work/
  to_parquet.py    csv -> parquet
  feats.py         базовые признаки: pctr и его ранг в выдаче, цена, совпадение запроса и заголовка
  emb.py           косинус эмбеддингов запроса и заголовка
  feats2.py        дополнительные текстовые и ценовые признаки
  feats4-8.py      связи между выдачами: объявление в других выдачах дня, у того же пользователя,
                   по тому же запросу, время между показами
  load2.py         сборка признаков в одну таблицу
  cfg_final.py     итоговый набор моделей
  exp.py           валидация по дням
  final.py         обучение на всех днях и прогноз test
  make_sub3.py     бленд и submission.csv
  common.py        NDCG@10 в точности как в задании
```

Остальные скрипты в `work/` относятся к гипотезам, которые не вошли в решение, их результаты есть в отчёте: target encoding (`feats3.py`, `te.py`), Ridge на TF-IDF (`ridge.py`), кросс-энкодер (`ce.py`), направление изменения `pctr` (`feats9.py`), LightGBM и каскад (`train.py`, `m2.py`, `stage2.py`), конфигурации экспериментов (`cfg_*.py`).
