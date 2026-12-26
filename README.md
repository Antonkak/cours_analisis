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
  EDA.md                      план разведочного анализа обоих датасетов
  enrichment.md               ручное обогащение SPML: источники, квоты, правила отбора и итоги разметки
  enrichment_audio.md         ручное обогащение TurnBench: постановка, выбор источника, сбор, разметка
  codebook_spml.md            правила разметки собранных промптов
  codebook_eot.md             правила разметки реплик
  eda_spml_results.md         результаты программного EDA исходного SPML
  synthetic_spml_results.md   оценка качества синтетики и анализ до/после обогащения (SPML)
  experiments_spml_results.md сводка 5-fold экспериментов и шумоустойчивости (SPML)
data/
  manual/                     собранные промпты SPML (collected.csv, 110 шт.), боты, источники
  manual_audio/               опись собранных разговоров, источники, задачи разметки
                              (raw/ и turns_audio/ не в git, восстанавливаются по описи)
  annotations/                выгрузки проектов Label Studio со всей разметкой (*_labelstudio.json)
                              и итоговые метки после разбора расхождений (*_labels.csv)
  synthetic/dialogs/          тексты синтетических разговоров (TurnBench)
  raw/, cache/, processed/    исходные выгрузки, кеши моделей/NLTK и обработанные данные (не в git)
scripts/
  download_audio.py           скачивание аудио собранных разговоров по описи
  make_turn_tasks.py          задачи-разговоры с предразметкой отрезков речи для Label Studio
  setup_labelstudio_spml.py   проект разметки промптов в Label Studio
  annotation_agreement.py     согласие аннотаторов (процент совпадений, каппа Коэна) и время разметки
  fetch_spml_extra_candidates.py  выгрузка SPML и кандидатов для добора из открытых источников
notebooks/
  turnbench_eda.ipynb               разведочный анализ TurnBench
  turnbench_dataset.ipynb           единый набор точек для обучения: TurnBench и собранные разговоры
  turnbench_synthetic.ipynb         создание синтетических разговоров
  turnbench_synthetic_quality.ipynb проверка качества синтетики
  turnbench_enriched_eda.ipynb      анализ данных после обогащения
  turnbench_training.ipynb          обучение на разных вариантах данных и выводы
src/
  common/                     общие метрики, 95% ДИ по фолдам, профилировщик времени/памяти, стиль графиков
  spml/                       EDA, банк LLM-синтетики, генератор >= 100% синтетики, оценка качества, обучение V0..V5
  turns/
    gold.py                   эталон TurnBench: концы реплик и паузы по разметке трёх аннотаторов
    audio.py                  чтение аудио TurnBench и признаки дорожек
    dataset.py                точки для обучения из дорожек и разметки
    synthetic.py              озвучка синтетических разговоров
    training.py               сети, варианты данных и обучение
results/
  spml/                       JSON/CSV-отчёты и 12 графиков (300 dpi) по SPML
  turns/                      графики EDA, JSON-результаты и сводные CSV обучения TurnBench
report/
  main.tex                    корневой файл отчёта по ГОСТ 7.32 (XeLaTeX / Overleaf)
  sections/                   модульные разделы отчёта (00–08)
  figures/                    автономные копии графиков для сборки PDF
```

## Библиотеки и инструменты

- **Python:** 3.12
- **Численные расчёты, таблицы и аудио:** `numpy`, `scipy`, `pandas`, `pyarrow`, `soundfile`
- **Машинное обучение и нейросети:** `scikit-learn`, `torch`
- **NLP, языковые модели, TTS и загрузка корпусов:** `transformers`, `huggingface-hub`, `nltk`, `piper-tts`
- **Визуализация, ноутбуки и мониторинг ресурсов:** `matplotlib`, `psutil`, `notebook` (Jupyter)
- **Разметка данных:** `label-studio==1.23.2`

Установка зависимостей (зафиксированные версии для окружения SPML + дополнительные пакеты TurnBench — в `requirements.txt`; для обучения TurnBench на GPU NVIDIA см. шаг 5 ниже):

```bash
pip install -r requirements.txt
```

## Воспроизведение пайплайна SPML (текст)

1. Выгрузить исходный корпус SPML в `data/raw/` (если ещё не загружен):

   ```bash
   python scripts/fetch_spml_extra_candidates.py
   ```

2. Выполнить разведочный анализ исходных данных (EDA):

   ```bash
   python src/spml/eda.py
   ```

3. Подготовить сгруппированные 5-fold разбиения (`StratifiedGroupKFold` по `System Prompt`), ручную выборку (`110` шт.) и синтетику (`16 130` шт. = `100,74 %` от исходного корпуса, включая `110` LLM-примеров и `16 020` NLP-аугментаций):

   ```bash
   python src/spml/generate_synthetic.py
   ```

4. Рассчитать перплексию (`distilgpt2`), тесты Колмогорова–Смирнова / Манна–Уитни, визуализацию `t-SNE` и анализ датасетов до/после обогащения:

   ```bash
   python src/spml/evaluate_synthetic.py
   ```

5. Обучить модель `PromptMLP` на 6 вариантах (`V0_base`..`V5_full`) × 5 фолдов, оценить разброс по фолдам, кривые обучения, шумоустойчивость и вычислительные затраты:

   ```bash
   python src/spml/train_experiments.py
   ```

## Краткий анализ SPML до и после обогащения

- **Исходный датасет:** 16 012 строк (16 011 с непустым `User Prompt`, 840 уникальных ботов), дисбаланс 21,7 % безопасных / 78,3 % атак, медиана длины — 77 символов у безопасных и 412 у атак, 0 % шаблонов `DAN`.
- **Ручное обогащение:** 110 проверенных примеров (55 безопасных / 55 атак, по 11 атак на 5 ботов; согласие двух аннотаторов 87,3 %, κ = 0,745, суммарное время разметки 75,2 мин).
- **Синтетическое обогащение:** 16 130 примеров (100,74 % от исходного: 110 LLM-промптов + 16 020 NLP-аугментаций без утечки фолдов). На фолде 0 словарь train вырос с 12 669 (`V0_base`) до 14 841 слова (`V5_full`).
- **Эффект на модели (5-fold CV):** на чистой валидации лучший баланс показал `V3_joint_eq` (`Accuracy = 0,9928 ± 0,0016`, `F1-macro = 0,9894 ± 0,0022`, `ROC-AUC = 0,9995 ± 0,0001`). На тесте с сильным текстовым шумом (`Heavy`) деградация `F1-macro` сократилась с **−19,34 п.п.** (`V0_base`) до **−12,75 п.п.** (`V2_synth_eq`, +110 LLM) и **−8,99 п.п.** (`V5_full`). Подробности — в [`docs/synthetic_spml_results.md`](docs/synthetic_spml_results.md) и [`docs/experiments_spml_results.md`](docs/experiments_spml_results.md).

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

## Сборка отчёта (ГОСТ 7.32)

Исходники отчёта находятся в `report/`. Для сборки PDF загрузите содержимое папки `report/` в Overleaf (компилятор **XeLaTeX**) или соберите локально при установленном TeX Live / Tectonic:

```bash
cd report
xelatex main.tex
xelatex main.tex
```

## Как создать проект разметки промптов с нуля

Проект без разметки создаёт `scripts/setup_labelstudio_spml.py`
(Label Studio должен быть запущен с `--enable-legacy-api-token`, токен — в `LS_TOKEN`). После разметки выгрузить
проект в JSON и посчитать согласие: `python scripts/annotation_agreement.py data/annotations/spml_labelstudio.json`.
Для проекта с репликами используйте `python scripts/annotation_agreement.py data/annotations/turns_labelstudio.json`.
