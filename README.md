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
  annotations/                выгрузки проектов Label Studio (*_labelstudio.json)
                              и итоговые метки (*_labels.csv)
  raw/, cache/, processed/    исходные выгрузки, кеши моделей/NLTK и обработанные parquet (не в git)
scripts/
  download_audio.py           скачивание аудио собранных разговоров по описи
  make_turn_tasks.py          задачи-разговоры с предразметкой отрезков речи для Label Studio
  setup_labelstudio_spml.py   проект разметки промптов в Label Studio
  setup_labelstudio_turns.py  проект разметки реплик в Label Studio
  import_labelstudio.py       оба проекта с готовой разметкой в свой Label Studio
  annotation_agreement.py     согласие аннотаторов (процент совпадений, каппа Коэна) и время разметки
  fetch_spml_extra_candidates.py  выгрузка SPML и кандидатов для добора из открытых источников
src/
  common/                     общие метрики, 95% ДИ по фолдам, профилировщик времени/памяти, стиль графиков
  spml/                       EDA, банк LLM-синтетики, генератор >= 100% синтетики, оценка качества, обучение V0..V5
results/
  spml/                       JSON/CSV-отчёты и 12 графиков (300 dpi) по SPML
report/
  main.tex                    корневой файл отчёта по ГОСТ 7.32 (XeLaTeX / Overleaf)
  sections/                   модульные разделы отчёта (00–08)
  figures/spml/               автономные копии графиков для сборки PDF
```

## Библиотеки и инструменты

- **Python:** 3.12
- **Численные расчёты и табличные данные:** `numpy==2.2.6`, `scipy==1.18.1`, `pandas==2.2.3`, `pyarrow==24.0.0`
- **Машинное обучение и нейросети:** `scikit-learn==1.6.1`, `torch==2.5.1`
- **NLP, языковые модели и загрузка корпусов:** `transformers==4.57.1`, `huggingface-hub==0.36.0`, `nltk==3.10.4`
- **Визуализация и мониторинг ресурсов:** `matplotlib==3.10.0`, `psutil==6.1.0`
- **Разметка данных:** `label-studio==1.23.2`

Установка зависимостей:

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

## Сборка отчёта (ГОСТ 7.32)

Исходники отчёта находятся в `report/`. Для сборки PDF загрузите содержимое папки `report/` в Overleaf (компилятор **XeLaTeX**) или соберите локально при установленном TeX Live:

```bash
cd report
xelatex main.tex
xelatex main.tex
```

## Как открыть и поправить разметку

Вся разметка лежит в `data/annotations/` — это выгрузки проектов Label Studio в формате JSON.
Чтобы открыть её у себя в Label Studio:

1. Установить зависимости: `pip install -r requirements.txt`.
2. Скачать аудио и подготовить дорожки разговоров (около 400 МБ, нужно только для проекта с репликами):

   ```bash
   python scripts/download_audio.py
   python scripts/make_turn_tasks.py
   ```

3. Запустить Label Studio с раздачей локальных файлов из `data/manual_audio`:

   ```bash
   set LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
   set LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=<путь к репозиторию>\data\manual_audio
   label-studio start --port 8080 --enable-legacy-api-token
   ```

4. Завести в Label Studio учётные записи обоих аннотаторов (каждый регистрируется со своей почтой).
5. Взять токен доступа (Account & Settings → Legacy Token), записать в `LS_TOKEN` и загрузить проекты:

   ```bash
   set LS_TOKEN=<токен>
   python scripts/import_labelstudio.py --annotator 1=<почта Егора> --annotator 4=<почта Антона>
   ```

6. Поправить разметку в Label Studio — каждый под своей учётной записью.
7. Выгрузить проект (Export → JSON), положить файл поверх `data/annotations/spml_labelstudio.json` или
   `data/annotations/turns_labelstudio.json` и пересчитать согласие:

   ```bash
   python scripts/annotation_agreement.py data/annotations/spml_labelstudio.json
   python scripts/annotation_agreement.py data/annotations/turns_labelstudio.json
   ```
