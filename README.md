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
  eda_spml_results.md         результаты EDA исходного SPML
  synthetic_spml_results.md   оценка качества синтетики и анализ до/после обогащения (SPML)
  experiments_spml_results.md сводка 5-fold экспериментов и шумоустойчивости (SPML)
data/
  manual/                     собранные промпты SPML (collected.csv, 110 шт.), боты, источники
  manual_audio/               опись собранных разговоров, источники, задачи разметки
                              (raw/ и turns_audio/ не в git, восстанавливаются по описи)
  annotations/                выгрузки проектов Label Studio (*_labelstudio.json)
                              и итоговые метки после разбора расхождений (*_labels.csv)
  synthetic/
    spml_llm_prompts.json     банк из 110 LLM-промптов для SPML (55/55)
    dialogs/                  тексты синтетических разговоров (TurnBench)
  raw/, cache/, processed/    исходные выгрузки, кеши моделей/NLTK и обработанные данные (не в git)
scripts/
  download_audio.py           скачивание аудио собранных разговоров по описи
  make_turn_tasks.py          задачи-разговоры с предразметкой отрезков речи для Label Studio
  setup_labelstudio_spml.py   проект разметки промптов в Label Studio
  annotation_agreement.py     согласие аннотаторов (процент совпадений, каппа Коэна) и время разметки
  fetch_spml_extra_candidates.py  выгрузка SPML и кандидатов для добора из открытых источников
notebooks/
  spml_eda.ipynb                    разведочный анализ SPML
  spml_synthetic.ipynb              фолды, ручной сбор и генерация синтетики SPML
  spml_synthetic_quality.ipynb      проверка качества синтетики и анализ до/после (SPML)
  spml_training.ipynb               обучение PromptMLP на 6 вариантах, шум и ресурсы (SPML)
  turnbench_eda.ipynb               разведочный анализ TurnBench
  turnbench_dataset.ipynb           единый набор точек для обучения: TurnBench и собранные разговоры
  turnbench_synthetic.ipynb         создание синтетических разговоров
  turnbench_synthetic_quality.ipynb проверка качества синтетики
  turnbench_enriched_eda.ipynb      анализ данных после обогащения
  turnbench_training.ipynb          обучение на разных вариантах данных и выводы
src/
  common/                     общие метрики, 95% ДИ по фолдам, профилировщик времени/памяти, стиль графиков
  turns/
    gold.py                   эталон TurnBench: концы реплик и паузы по разметке трёх аннотаторов
    audio.py                  чтение аудио TurnBench и признаки дорожек
    dataset.py                точки для обучения из дорожек и разметки
    synthetic.py              озвучка синтетических разговоров
    training.py               сети, варианты данных и обучение
results/
  spml/                       JSON/CSV-отчёты и графики по SPML
  turns/                      графики EDA, JSON-результаты и сводные CSV обучения TurnBench
report/
  main.tex                    корневой файл отчёта по ГОСТ 7.32 (XeLaTeX / Tectonic)
  sections/                   разделы отчёта (00–08)
  figures/                    копии графиков и скриншоты платформы МАИ «Сайбокс» (SciBox)
```

## Библиотеки и инструменты

- **Python:** 3.12
- **Численные расчёты, таблицы и аудио:** `numpy`, `scipy`, `pandas`, `pyarrow`, `soundfile`
- **Машинное обучение и нейросети:** `scikit-learn`, `torch`
- **NLP, языковые модели, TTS и загрузка корпусов:** `transformers`, `huggingface-hub`, `nltk`, `piper-tts`
- **Визуализация, ноутбуки и мониторинг ресурсов:** `matplotlib`, `psutil`, `notebook` (Jupyter)
- **Разметка данных:** платформа МАИ «Сайбокс» (SciBox, сервер Label Studio 1.14.0), локально `label-studio==1.23.2`

Установка зависимостей (для обучения TurnBench на GPU NVIDIA см. шаг 5 ниже):

```bash
pip install -r requirements.txt
```

## Воспроизведение пайплайна SPML (текст)

1. Выгрузить исходный корпус SPML в `data/raw/` (если ещё не загружен):

   ```bash
   python scripts/fetch_spml_extra_candidates.py
   ```

2. Открыть и выполнить по порядку ноутбуки в `notebooks/`:
   - `notebooks/spml_eda.ipynb` — разведочный анализ исходного корпуса SPML;
   - `notebooks/spml_synthetic.ipynb` — 5-fold разбиение (`StratifiedGroupKFold` по `System Prompt`), ручная выборка (110 шт.) и синтетика (16 130 шт. = 100,74 %: 110 LLM из `data/synthetic/spml_llm_prompts.json` + 16 020 NLP-аугментаций; для полной перегенерации поставьте `REGENERATE = True`);
   - `notebooks/spml_synthetic_quality.ipynb` — перплексия (`distilgpt2`), тесты Колмогорова–Смирнова и Манна–Уитни, `t-SNE` и сравнение до/после;
   - `notebooks/spml_training.ipynb` — обучение `PromptMLP` на 6 вариантах (`V0_base`..`V5_full`) × 5 фолдов, кривые обучения, шумоустойчивость и время/память (для полного переобучения поставьте `RETRAIN = True`).

## Краткие итоги SPML

- **Исходный датасет:** 16 011 валидных строк (840 ботов), перекос 21,7 % обычных / 78,3 % атак, 0 % шаблонов `DAN`.
- **Ручное обогащение:** 110 примеров (55/55; согласие 87,3 %, κ = 0,745, 75,2 мин).
- **Синтетика:** 16 130 примеров (100,74 %: 110 LLM + 16 020 NLP без утечки фолдов).
- **Результаты (5-fold CV):** лучший чистый баланс у `V3_joint_eq` (`Accuracy = 0,9928 ± 0,0016`, `F1-macro = 0,9894 ± 0,0022`, `ROC-AUC = 0,9995 ± 0,0001`). На сильном шуме (`Heavy`) падение `F1-macro` сократилось с **−19,34 п.п.** (`V0_base`) до **−12,75 п.п.** (`V2_synth_eq`, +110 LLM) и **−8,99 п.п.** (`V5_full`).

## Воспроизведение пайплайна TurnBench (аудио)

Датасет открывается после принятия условий на его странице и входа в Hugging Face (`hf auth login`).

1. Выполнить `notebooks/turnbench_eda.ipynb` (при первом запуске скачает TurnBench 4,2 ГБ в `data/raw/turnbench/`).
2. Скачать аудио собранных разговоров: `python scripts/download_audio.py`.
3. Выполнить `notebooks/turnbench_dataset.ipynb` — набор точек в `data/processed/turns/`.
4. Выполнить `notebooks/turnbench_synthetic.ipynb` (~10 мин) и `notebooks/turnbench_synthetic_quality.ipynb`.
5. Выполнить `notebooks/turnbench_training.ipynb` (нужна видеокарта NVIDIA и PyTorch с CUDA: `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cu132`).

## Сборка отчёта (ГОСТ 7.32)

Исходники лежат в `report/`. Собирается в Overleaf (**XeLaTeX**) или локально через Tectonic / TeX Live:

```bash
cd report
xelatex main.tex
xelatex main.tex
```

## Разметка и расчёт согласия

Проект без разметки создаёт `scripts/setup_labelstudio_spml.py`
(нужен `LS_TOKEN`). После выгрузки JSON согласие и время считаются через:
`python scripts/annotation_agreement.py data/annotations/spml_labelstudio.json` и
`python scripts/annotation_agreement.py data/annotations/turns_labelstudio.json`.
