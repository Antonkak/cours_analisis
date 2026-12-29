# Ручное и синтетическое обогащение данных

[Отчёт, PDF](report/main.pdf) · [Исходники отчёта, ZIP](https://github.com/Antonkak/cours_analisis/releases/download/coursework-2026/report-source.zip) · [Результаты SPML](results/spml/tables_summary.csv) · [Результаты TurnBench](results/turns/training/summary.csv)

Проверяем, когда имеет смысл вручную собирать новые примеры и когда помогает генерация. В SPML модель распознаёт запросы, нарушающие инструкции чат-бота. В TurnBench по первым 200 мс паузы определяет, закончил ли человек говорить.

## Данные

| Задача | Основа эксперимента | Ручной сбор | Синтетика |
|---|---:|---:|---:|
| SPML | 1 000 атак и 1 000 безопасных запросов | 55 атак и 55 безопасных | 2 000 изменённых сообщений и 110 запросов LLM |
| TurnBench | 10 356 пауз в 38 диалогах | 382 паузы в 10 разговорах | 11 786 пауз в 295 озвучках |

Полный [SPML](https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection) (MIT) содержит 16 012 строк. Для анализа корпуса учитываем все строки, для обучения и проверки используем [фиксированную выборку](results/spml/sample.csv) из 2 000 строк. В ней 764 системные инструкции. Пять инструкций из ручного сбора исключены. Исходный [TurnBench Dev Set](https://huggingface.co/datasets/mundo-ai/turn-benchmark-dev) распространяется по Dataset Public License v1.0.

В каждом из пяти разбиений проверяем модель на других ботах или парах собеседников. Новые примеры добавляем только в обучение. Копии сообщений из проверочного фолда тоже исключаем. Для сравнения при равном объёме берём по 110 сообщений или по 382 аудиоточки с одинаковыми долями классов.

## SciBox и Label Studio

На страницах 8–11 отчёта показаны список проектов в SciBox и оба интерфейса Label Studio. В «SPML: атака или нет» на один запрос приходится две аннотации. В «TurnBench: реплики» одна задача охватывает обе дорожки разговора. Из 543 размеченных пауз удалось сопоставить со звуком 382.

- [Правила для сообщений](docs/codebook_spml.md) и [источники текстов](data/manual/sources.csv)
- [Правила для диалогов](docs/codebook_eot.md) и [источники аудио](data/manual_audio/sources.csv)
- [Выгрузки и итоговые метки](data/annotations/) и [расчёт согласия](scripts/annotation_agreement.py)

## Что получилось

На исходном тексте базовая модель ошиблась 18 раз из 2 000, с ручной добавкой — 14 раз. При сильных искажениях F1-macro составил 0,687 без добавок, 0,793 с ручными примерами и 0,898 со 110 запросами LLM. [Протоколы 30 запусков](results/spml/experiments_summary.json) содержат метрики по фолдам и эпохам.

На полном TurnBench средняя PR-AUC исходной CRNN и CRNN с ручной добавкой округляется до 0,324. При SNR 5 дБ вариант с очисткой и искажениями дал 0,222 против 0,185 у исходной модели. Устойчивое преимущество подтвердить не удалось (парный тест, p = 0,092).

При [10% обучающих точек TurnBench](results/turns/training/summary_sizes.csv) реальные записи дали 0,261 против 0,241 у равного количества синтезированных пауз (p = 0,007). При сравнении с исходной CRNN без добавок получилось p = 0,055. Эти сравнения проводились без поправки на число опытов. Контрольная модель Whisper tiny дала 0,378 на полном TurnBench.

## Как повторить расчёты

Использовали Python 3.12 и Jupyter. Для таблиц и признаков нужны pandas, PyArrow, NumPy, SciPy и scikit-learn, для обучения — PyTorch, для обработки текстов — NLTK и Transformers. Звук читаем через SoundFile, диалоги озвучиваем в Piper. Для графиков используем Matplotlib, для замеров памяти — psutil.

Из корня проекта установите зависимости и при необходимости загрузите полный SPML.

```bash
python -m pip install -r requirements.txt
python -c "from scripts.fetch_spml_extra_candidates import download_spml; download_spml()"
```

Запускайте ноутбуки из каталога `notebooks/`.

1. [Анализ SPML](notebooks/spml_eda.ipynb) показывает исходный корпус и отдельно проверяет выборку по индексам.
2. [Подготовка SPML](notebooks/spml_synthetic.ipynb) собирает четыре таблицы Parquet и архив `archives/spml.zip`. По умолчанию использует сохранённые индексы и номера фолдов. Набор из 110 запросов LLM уже входит в 2 110 строк общей синтетики.
3. [Проверка синтетики](notebooks/spml_synthetic_quality.ipynb) и [обучение](notebooks/spml_training.ipynb) читают готовые результаты. Для полного пересчёта установите `RECOMPUTE = True` и `RETRAIN = True` соответственно. После нового отбора строк пересчитайте оба результата.
4. Для аудио следуйте [инструкции по сбору](docs/enrichment_audio.md). Основные этапы — [подготовка точек](notebooks/turnbench_dataset.ipynb), [синтез речи](notebooks/turnbench_synthetic.ipynb), [сравнение источников](notebooks/turnbench_synthetic_quality.ipynb) и [обучение](notebooks/turnbench_training.ipynb). Реализация обработки и моделей находится в [src/turns](src/turns/).

Скачайте архивы [spml.zip](https://github.com/Antonkak/cours_analisis/releases/download/coursework-2026/spml.zip) и [turns.zip](https://github.com/Antonkak/cours_analisis/releases/download/coursework-2026/turns.zip) из [релиза курсовой](https://github.com/Antonkak/cours_analisis/releases/tag/coursework-2026). Распакуйте их в корень проекта для восстановления `data/processed/`. Сводные таблицы и графики находятся в `results/`.

Условия использования исходных наборов и описания изменений приведены в `SOURCES.md` внутри каждого архива. Для TurnBench обязательно соблюдать Dataset Public License v1.0, включая запрет на клонирование голоса и ограничение использования некоммерческими целями.

Для сборки отчёта перейдите в каталог `report/` и дважды выполните `xelatex main.tex` или один раз `tectonic main.tex`.
