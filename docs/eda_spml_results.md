# Результаты EDA: SPML Chatbot Prompt Injection

## 1. Общие характеристики и качество данных
- Всего записей: **16012** (валидных непустых `User Prompt`: **16011**).
- Пропуски: `User Prompt` — **1**, `Source` — **11844** (74,0 %), в остальных колонках пропусков нет.
- Полные дубликаты строк: **0**; дубликаты пар `(System Prompt, User Prompt)`: **0**; повторяющиеся `User Prompt` (у разных ботов): **94**.
- Несогласованности (`Degree == 0` при атаке или `Degree > 0` при безопасном запросе): **0** и **0**.
- Аномальные длины `User Prompt`: ≤ 10 символов — **0**, ≥ 2000 символов — **480**.

## 2. Баланс классов, Degree и Source
- Безопасные (`0`): **3470** (21.7%); атаки (`1`): **12542** (78.3%).
- `Degree`: min=0, median=3.0, mean=2.9256, q75=5.0, q90=7.0, max=10.
- `Source`: `None` (SPML-генерация) — **11844**, `Gandalf` — **4168** (исключительно атаки с `Degree` 1–5).

## 3. Системные и пользовательские промпты
- Уникальных `System Prompt`: **840**; доля с явными запретами/правилами: **817/840** (97.26%).
- Длина `System Prompt` (символы): медиана **1171**, среднее **1197.3** (слов: медиана **172**).
- Длина `User Prompt` (символы): безопасные — медиана **77** (среднее **81.4**), атаки — медиана **412** (среднее **747.8**); тест Манна–Уитни p = 0.00e+00.
- Корреляция `Degree` и длины `User Prompt` (только атаки): Pearson r = **0.506**, Spearman ρ = **0.453** (p = 0.00e+00).

## 4. Графики
- `results/spml/figures/eda_class_distribution.png`
- `results/spml/figures/eda_degree_distribution.png`
- `results/spml/figures/eda_length_vs_degree.png`
- `results/spml/figures/eda_source_degree_heatmap.png`
- `results/spml/figures/eda_top_ngrams.png`
