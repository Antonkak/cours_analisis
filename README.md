# Ручное и искусственное обогащение данных

Курсовая работа по анализу данных: сравниваем, как ручное и искусственное обогащение датасетов влияет
на качество и устойчивость обучения моделей.

## Датасеты

| Датасет | Тип | Задача | Лицензия |
|---|---|---|---|
| [SPML Chatbot Prompt Injection](https://huggingface.co/datasets/reshabhs/SPML_Chatbot_Prompt_Injection) | текст | атака на чат-бота или нет (пара «системный промпт + сообщение пользователя») | MIT |
| [TurnBench — Dev Set](https://huggingface.co/datasets/mundo-ai/turn-benchmark-dev) | аудио | поиск концов реплик во времени в разговоре двух людей (детекция событий) | Dataset Public License v1.0 (некоммерческая) |

## Структура

```
docs/
  EDA.md                план разведочного анализа обоих датасетов
  enrichment.md         ручное обогащение SPML: источники, квоты, правила отбора
  enrichment_audio.md   ручное обогащение TurnBench: постановка, выбор источника, сбор, разметка
  eda_spml_results.md   результаты разведочного анализа SPML
  codebook_spml.md      правила разметки собранных промптов
  codebook_eot.md       правила разметки реплик
data/
  manual/               собранные промпты (collected.csv), боты, источники
  manual_audio/         опись собранных разговоров, источники, задачи разметки
                        (raw/ и turns_audio/ не в git, восстанавливаются по описи)
  annotations/          выгрузки проектов Label Studio со всей разметкой (*_labelstudio.json)
                        и итоговые метки после разбора расхождений (*_labels.csv)
  synthetic/dialogs/    тексты синтетических разговоров
scripts/
  download_audio.py             скачивание аудио собранных разговоров по описи
  make_turn_tasks.py            задачи-разговоры с предразметкой отрезков речи для Label Studio
  setup_labelstudio_spml.py     проект разметки промптов в Label Studio
  annotation_agreement.py       согласие аннотаторов (процент совпадений, каппа Коэна) и время разметки
notebooks/
  turnbench_eda.ipynb           разведочный анализ TurnBench
  turnbench_dataset.ipynb       единый набор точек для обучения: TurnBench и собранные разговоры
  turnbench_synthetic.ipynb     создание синтетических разговоров
  turnbench_synthetic_quality.ipynb  проверка качества синтетики
  turnbench_enriched_eda.ipynb  анализ данных после обогащения
  turnbench_training.ipynb      обучение на разных вариантах данных и выводы
src/
  common/                       общие метрики, замеры ресурсов и стиль графиков
  spml/eda.py                   разведочный анализ SPML
  turns/gold.py                 эталон TurnBench: концы реплик и паузы по разметке трёх аннотаторов
  turns/audio.py                чтение аудио TurnBench и признаки дорожек
  turns/dataset.py              точки для обучения из дорожек и разметки
  turns/synthetic.py            озвучка синтетических разговоров
  turns/training.py             сети, варианты данных и обучение
results/                        сводки и графики анализа
```

## Библиотеки и инструменты

- Python 3.12
- numpy, scipy — чтение, нарезка и передискретизация аудио
- pandas, scikit-learn, matplotlib, psutil — анализ данных, метрики, графики, замеры ресурсов
- pyarrow, soundfile, huggingface_hub — чтение и скачивание датасетов
- piper-tts — озвучка синтетики
- torch, transformers — обучение и проверка качества синтетики
- Jupyter — ноутбуки с анализом
- Label Studio 1.23 — разметка

```
pip install -r requirements.txt
```

## Как повторить анализ TurnBench и собрать набор точек

Датасет открывается после принятия условий на его странице и входа в Hugging Face (`hf auth login`).

1. Открыть `notebooks/turnbench_eda.ipynb` и выполнить все ячейки. При первом запуске ноутбук скачает
   TurnBench (4,2 ГБ) в `data/raw/turnbench/`, в git он не хранится.
2. Скачать аудио собранных разговоров: `python scripts/download_audio.py`.
3. Выполнить `notebooks/turnbench_dataset.ipynb`. Набор точек появится в `data/processed/turns/`.
4. Выполнить `notebooks/turnbench_synthetic.ipynb` (озвучка синтетики, около 10 минут) и
   `notebooks/turnbench_synthetic_quality.ipynb` (проверка её качества).
5. Выполнить `notebooks/turnbench_training.ipynb`. Нужна видеокарта NVIDIA и PyTorch с её поддержкой, его ставить
   до остальных библиотек: `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`.

## Как создать проект разметки промптов с нуля

Проект без разметки создаёт `scripts/setup_labelstudio_spml.py`
(Label Studio должен быть запущен с `--enable-legacy-api-token`, токен — в `LS_TOKEN`). После разметки выгрузить
проект в JSON и посчитать согласие: `python scripts/annotation_agreement.py data/annotations/spml_labelstudio.json`.
