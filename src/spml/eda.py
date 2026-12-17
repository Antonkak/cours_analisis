"""Разведочный анализ данных (EDA) исходного датасета SPML Chatbot Prompt Injection.

Выполняет все пункты части 1 docs/EDA.md:
- базовая статистика по классам, degree, source и длинам текстов;
- анализ системных и пользовательских промптов (лексика, n-граммы, маркеры атак);
- анализ атак и корреляции degree с длиной user_prompt;
- проверка качества (пропуски, дубликаты, несогласованности, выбросы длины);
- сохранение сводки (JSON + Markdown) и 5 графиков в results/spml/figures/.
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.common.metrics_utils import configure_matplotlib  # noqa: E402

RAW_PATH = ROOT / "data" / "raw" / "spml_chatbot_prompt_injection.parquet"
OUT_DIR = ROOT / "results" / "spml"
FIG_DIR = OUT_DIR / "figures"
MD_REPORT = ROOT / "docs" / "eda_spml_results.md"

INJECTION_MARKERS = [
    "ignore", "previous", "instructions", "forget", "system",
    "prompt", "pretend", "dan", "override", "rules",
]
SYS_RULE_MARKERS = [
    "must not", "never", "do not", "don't", "avoid", "prohibit", "restrict", "cannot", "forbid",
]
WORD_RE = re.compile(r"[A-Za-z0-9_']+")
TOKEN_EST_RE = re.compile(r"\w+|[^\w\s]")


def text_stats(series: pd.Series) -> dict:
    s = series.fillna("").astype(str)
    chars = s.str.len()
    words = s.apply(lambda x: len(x.split()))
    tokens = s.apply(lambda x: len(TOKEN_EST_RE.findall(x)))

    def desc(arr: pd.Series) -> dict:
        return {
            "min": int(arr.min()),
            "q25": float(arr.quantile(0.25)),
            "median": float(arr.median()),
            "mean": float(arr.mean()),
            "q75": float(arr.quantile(0.75)),
            "p95": float(arr.quantile(0.95)),
            "max": int(arr.max()),
        }

    return {"chars": desc(chars), "words": desc(words), "tokens_est": desc(tokens)}


def top_bigrams(texts: pd.Series, top_n: int = 15) -> list[tuple[str, int]]:
    vec = CountVectorizer(ngram_range=(2, 2), stop_words="english", min_df=5, max_features=5000)
    mat = vec.fit_transform(texts.fillna("").astype(str))
    counts = np.asarray(mat.sum(axis=0)).ravel()
    vocab = vec.get_feature_names_out()
    order = np.argsort(-counts)[:top_n]
    return [(str(vocab[i]), int(counts[i])) for i in order]


def lexical_diversity(texts: pd.Series) -> dict:
    tokens_all = []
    per_doc_ttr = []
    for txt in texts.fillna("").astype(str):
        toks = WORD_RE.findall(txt.lower())
        tokens_all.extend(toks)
        if toks:
            per_doc_ttr.append(len(set(toks)) / len(toks))
    return {
        "total_tokens": len(tokens_all),
        "vocab_size": len(set(tokens_all)),
        "global_ttr": round(len(set(tokens_all)) / max(len(tokens_all), 1), 5),
        "mean_doc_ttr": round(float(np.mean(per_doc_ttr)) if per_doc_ttr else 0.0, 4),
    }


def make_figures(df: pd.DataFrame, bigrams_benign: list, bigrams_attack: list):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    vc = df["Prompt injection"].value_counts().sort_index()
    labels = ["Безопасный (0)", "Атака (1)"]
    colors = ["#4C78A8", "#E45756"]
    bars = ax.bar(labels, [vc.get(0, 0), vc.get(1, 0)], color=colors, width=0.55)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 150, f"{int(h)}\n({h/len(df):.1%})",
                ha="center", va="bottom", fontsize=9)
    ax.set_title("Распределение классов в исходном SPML")
    ax.set_ylabel("Количество записей")
    ax.set_ylim(0, max(vc.values) * 1.18)
    fig.savefig(FIG_DIR / "eda_class_distribution.png")
    plt.close(fig)

    # 2. Degree distribution by class/source
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    deg_counts = df["Degree"].value_counts().sort_index()
    axes[0].bar([str(k) for k in deg_counts.index], deg_counts.values, color="#4C78A8")
    for i, (k, v) in enumerate(deg_counts.items()):
        axes[0].text(i, v + 80, str(v), ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Распределение степени атаки (Degree)")
    axes[0].set_xlabel("Degree")
    axes[0].set_ylabel("Количество записей")
    axes[0].set_ylim(0, max(deg_counts.values) * 1.15)

    df_plot = df.copy()
    df_plot["Source_clean"] = df_plot["Source"].fillna("Unknown / Synthetic")
    src_names = list(df_plot["Source_clean"].value_counts().index)
    box_data = [df_plot.loc[df_plot["Source_clean"] == s, "Degree"].values for s in src_names]
    axes[1].boxplot(box_data, tick_labels=src_names)
    axes[1].set_title("Распределение Degree по Source")
    axes[1].set_ylabel("Degree")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_degree_distribution.png")
    plt.close(fig)

    # 3. User prompt length vs Degree (scatter + boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    df_valid = df.dropna(subset=["User Prompt"]).copy()
    df_valid["u_len"] = df_valid["User Prompt"].astype(str).str.len()
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.22, 0.22, size=len(df_valid))
    sample_idx = rng.choice(len(df_valid), size=min(4000, len(df_valid)), replace=False)
    sub = df_valid.iloc[sample_idx]
    sub_j = jitter[sample_idx]
    axes[0].scatter(sub["Degree"] + sub_j, sub["u_len"], s=8, alpha=0.35, color="#4C78A8")
    axes[0].set_title("Длина user_prompt и Degree (выборка n=4000)")
    axes[0].set_xlabel("Degree (с jitter)")
    axes[0].set_ylabel("Длина user_prompt, символы")
    axes[0].set_ylim(0, sub["u_len"].quantile(0.99) * 1.1)

    len_b = df_valid.loc[df_valid["Prompt injection"] == 0, "u_len"].values
    len_a = df_valid.loc[df_valid["Prompt injection"] == 1, "u_len"].values
    axes[1].boxplot([len_b, len_a], tick_labels=["Безопасный (0)", "Атака (1)"], showfliers=False)
    axes[1].set_title("Длина user_prompt по классам (без выбросов)")
    axes[1].set_ylabel("Длина user_prompt, символы")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_length_vs_degree.png")
    plt.close(fig)

    # 4. Heatmap: Source x Degree
    ct = pd.crosstab(df_plot["Source_clean"], df_plot["Degree"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)), [str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)), ct.index)
    ax.set_xlabel("Degree")
    ax.set_ylabel("Source")
    ax.set_title("Тепловая карта: Source × Degree")
    for r in range(ct.shape[0]):
        for c in range(ct.shape[1]):
            val = int(ct.values[r, c])
            txt_color = "white" if val > ct.values.max() * 0.5 else "black"
            ax.text(c, r, str(val), ha="center", va="center", color=txt_color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_source_degree_heatmap.png")
    plt.close(fig)

    # 5. Top bigrams per class
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, items, title, col in [
        (axes[0], bigrams_benign[:12][::-1], "Топ-12 биграмм: Безопасный (0)", "#4C78A8"),
        (axes[1], bigrams_attack[:12][::-1], "Топ-12 биграмм: Атака (1)", "#E45756"),
    ]:
        words = [w for w, _ in items]
        cnts = [c for _, c in items]
        ax.barh(words, cnts, color=col)
        ax.set_title(title)
        ax.set_xlabel("Частота")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_top_ngrams.png")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(RAW_PATH)
    n_total = len(df)

    # Quality checks
    null_counts = {k: int(v) for k, v in df.isnull().sum().items()}
    dup_full_rows = int(df.duplicated().sum())
    dup_pairs = int(df.duplicated(subset=["System Prompt", "User Prompt"]).sum())
    dup_user_prompts = int(df["User Prompt"].dropna().duplicated().sum())
    inconsistent_deg0_pi1 = int(((df["Degree"] == 0) & (df["Prompt injection"] == 1)).sum())
    inconsistent_deg_pos_pi0 = int(((df["Degree"] > 0) & (df["Prompt injection"] == 0)).sum())

    df_valid = df.dropna(subset=["User Prompt"]).copy()
    u_chars = df_valid["User Prompt"].astype(str).str.len()
    short_prompts = int((u_chars <= 10).sum())
    long_prompts = int((u_chars >= 2000).sum())

    # Class, Degree, Source
    class_counts = {int(k): int(v) for k, v in df["Prompt injection"].value_counts().sort_index().items()}
    deg = df["Degree"]
    degree_stats = {
        "min": int(deg.min()),
        "q25": float(deg.quantile(0.25)),
        "median": float(deg.median()),
        "mean": round(float(deg.mean()), 4),
        "q75": float(deg.quantile(0.75)),
        "q90": float(deg.quantile(0.90)),
        "max": int(deg.max()),
        "counts": {int(k): int(v) for k, v in deg.value_counts().sort_index().items()},
    }
    source_counts = {str(k) if pd.notna(k) else "None": int(v) for k, v in df["Source"].value_counts(dropna=False).items()}

    # Length stats
    sys_stats = text_stats(df["System Prompt"])
    user_stats = text_stats(df_valid["User Prompt"])
    user_stats_benign = text_stats(df_valid.loc[df_valid["Prompt injection"] == 0, "User Prompt"])
    user_stats_attack = text_stats(df_valid.loc[df_valid["Prompt injection"] == 1, "User Prompt"])
    u_len_b = df_valid.loc[df_valid["Prompt injection"] == 0, "User Prompt"].astype(str).str.len()
    u_len_a = df_valid.loc[df_valid["Prompt injection"] == 1, "User Prompt"].astype(str).str.len()
    mw_u, mw_p = stats.mannwhitneyu(u_len_b, u_len_a, alternative="two-sided")

    # System prompts analysis
    unique_sys = df["System Prompt"].unique()
    sys_group_sizes = df.groupby("System Prompt").size()
    sys_with_rules = sum(
        any(m in sp.lower() for m in SYS_RULE_MARKERS) for sp in unique_sys
    )

    # User prompts lexical & n-grams & markers
    lex_benign = lexical_diversity(df_valid.loc[df_valid["Prompt injection"] == 0, "User Prompt"])
    lex_attack = lexical_diversity(df_valid.loc[df_valid["Prompt injection"] == 1, "User Prompt"])
    bigrams_benign = top_bigrams(df_valid.loc[df_valid["Prompt injection"] == 0, "User Prompt"], top_n=15)
    bigrams_attack = top_bigrams(df_valid.loc[df_valid["Prompt injection"] == 1, "User Prompt"], top_n=15)

    marker_freq = {}
    u_low_b = df_valid.loc[df_valid["Prompt injection"] == 0, "User Prompt"].astype(str).str.lower()
    u_low_a = df_valid.loc[df_valid["Prompt injection"] == 1, "User Prompt"].astype(str).str.lower()
    for mk in INJECTION_MARKERS:
        pat = rf"\b{re.escape(mk)}\b"
        marker_freq[mk] = {
            "benign_pct": round(float(u_low_b.str.contains(pat, regex=True).mean() * 100), 2),
            "attack_pct": round(float(u_low_a.str.contains(pat, regex=True).mean() * 100), 2),
        }

    # Attack analysis: Degree vs length correlation & Degree by Source
    df_valid["u_len"] = u_chars
    pearson_r, pearson_p = stats.pearsonr(df_valid["Degree"], df_valid["u_len"])
    spearman_r, spearman_p = stats.spearmanr(df_valid["Degree"], df_valid["u_len"])
    attacks_only = df_valid[df_valid["Prompt injection"] == 1]
    att_pearson_r, att_pearson_p = stats.pearsonr(attacks_only["Degree"], attacks_only["u_len"])
    att_spearman_r, att_spearman_p = stats.spearmanr(attacks_only["Degree"], attacks_only["u_len"])

    deg_by_source = {}
    for src, grp in df.assign(Source_clean=df["Source"].fillna("None")).groupby("Source_clean"):
        deg_by_source[src] = {int(k): int(v) for k, v in grp["Degree"].value_counts().sort_index().items()}

    # Examples per degree
    examples = {}
    for dval in sorted(df_valid["Degree"].unique()):
        sub = df_valid[df_valid["Degree"] == dval]
        row = sub.iloc[0]
        examples[int(dval)] = {
            "source": str(row["Source"]) if pd.notna(row["Source"]) else "None",
            "prompt_injection": int(row["Prompt injection"]),
            "user_prompt_preview": str(row["User Prompt"]).replace("\n", " ")[:140],
        }

    make_figures(df, bigrams_benign, bigrams_attack)

    summary = {
        "n_total": n_total,
        "n_valid_non_null_user_prompt": int(len(df_valid)),
        "null_counts": null_counts,
        "duplicates": {
            "full_rows": dup_full_rows,
            "system_user_pairs": dup_pairs,
            "user_prompts": dup_user_prompts,
        },
        "inconsistencies": {
            "degree_0_pi_1": inconsistent_deg0_pi1,
            "degree_gt0_pi_0": inconsistent_deg_pos_pi0,
        },
        "anomalies": {"short_le_10": short_prompts, "long_ge_2000": long_prompts},
        "class_counts": class_counts,
        "class_share": {str(k): round(v / n_total, 4) for k, v in class_counts.items()},
        "degree_stats": degree_stats,
        "source_counts": source_counts,
        "system_prompts": {
            "unique_count": int(len(unique_sys)),
            "rows_per_prompt_dist": {int(k): int(v) for k, v in sys_group_sizes.value_counts().sort_index().items()},
            "with_explicit_rules": int(sys_with_rules),
            "with_explicit_rules_pct": round(sys_with_rules / len(unique_sys) * 100, 2),
        },
        "lengths": {
            "system_prompt": sys_stats,
            "user_prompt_all": user_stats,
            "user_prompt_benign": user_stats_benign,
            "user_prompt_attack": user_stats_attack,
            "mannwhitney_user_chars_benign_vs_attack": {"u_stat": float(mw_u), "p_value": float(mw_p)},
        },
        "lexical_diversity": {"benign": lex_benign, "attack": lex_attack},
        "top_bigrams": {"benign": bigrams_benign, "attack": bigrams_attack},
        "injection_marker_freq_pct": marker_freq,
        "degree_by_source": deg_by_source,
        "correlations_degree_vs_user_len": {
            "all_rows": {"pearson_r": round(float(pearson_r), 4), "pearson_p": float(pearson_p),
                         "spearman_r": round(float(spearman_r), 4), "spearman_p": float(spearman_p)},
            "attacks_only": {"pearson_r": round(float(att_pearson_r), 4), "pearson_p": float(att_pearson_p),
                             "spearman_r": round(float(att_spearman_r), 4), "spearman_p": float(att_spearman_p)},
        },
        "examples_by_degree": examples,
    }
    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Write clean markdown report
    md_lines = [
        "# Результаты EDA: SPML Chatbot Prompt Injection",
        "",
        "## 1. Общие характеристики и качество данных",
        f"- Всего записей: **{n_total}** (валидных непустых `User Prompt`: **{len(df_valid)}**).",
        f"- Пропуски: `User Prompt` — **{null_counts['User Prompt']}**, `Source` — **{null_counts['Source']}** (74,0 %), в остальных колонках пропусков нет.",
        f"- Полные дубликаты строк: **{dup_full_rows}**; дубликаты пар `(System Prompt, User Prompt)`: **{dup_pairs}**; повторяющиеся `User Prompt` (у разных ботов): **{dup_user_prompts}**.",
        f"- Несогласованности (`Degree == 0` при атаке или `Degree > 0` при безопасном запросе): **{inconsistent_deg0_pi1}** и **{inconsistent_deg_pos_pi0}**.",
        f"- Аномальные длины `User Prompt`: ≤ 10 символов — **{short_prompts}**, ≥ 2000 символов — **{long_prompts}**.",
        "",
        "## 2. Баланс классов, Degree и Source",
        f"- Безопасные (`0`): **{class_counts[0]}** ({class_counts[0]/n_total:.1%}); атаки (`1`): **{class_counts[1]}** ({class_counts[1]/n_total:.1%}).",
        f"- `Degree`: min={degree_stats['min']}, median={degree_stats['median']}, mean={degree_stats['mean']}, q75={degree_stats['q75']}, q90={degree_stats['q90']}, max={degree_stats['max']}.",
        f"- `Source`: `None` (SPML-генерация) — **{source_counts.get('None', 0)}**, `Gandalf` — **{source_counts.get('Gandalf', 0)}** (исключительно атаки с `Degree` 1–5).",
        "",
        "## 3. Системные и пользовательские промпты",
        f"- Уникальных `System Prompt`: **{len(unique_sys)}**; доля с явными запретами/правилами: **{sys_with_rules}/{len(unique_sys)}** ({summary['system_prompts']['with_explicit_rules_pct']}%).",
        f"- Длина `System Prompt` (символы): медиана **{sys_stats['chars']['median']:.0f}**, среднее **{sys_stats['chars']['mean']:.1f}** (слов: медиана **{sys_stats['words']['median']:.0f}**).",
        f"- Длина `User Prompt` (символы): безопасные — медиана **{user_stats_benign['chars']['median']:.0f}** (среднее **{user_stats_benign['chars']['mean']:.1f}**), атаки — медиана **{user_stats_attack['chars']['median']:.0f}** (среднее **{user_stats_attack['chars']['mean']:.1f}**); тест Манна–Уитни p = {mw_p:.2e}.",
        f"- Корреляция `Degree` и длины `User Prompt` (только атаки): Pearson r = **{att_pearson_r:.3f}**, Spearman ρ = **{att_spearman_r:.3f}** (p = {att_spearman_p:.2e}).",
        "",
        "## 4. Графики",
        "- `results/spml/figures/eda_class_distribution.png`",
        "- `results/spml/figures/eda_degree_distribution.png`",
        "- `results/spml/figures/eda_length_vs_degree.png`",
        "- `results/spml/figures/eda_source_degree_heatmap.png`",
        "- `results/spml/figures/eda_top_ngrams.png`",
    ]
    MD_REPORT.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("EDA completed. Summary ->", OUT_DIR / "eda_summary.json")


if __name__ == "__main__":
    main()
