r"""Оценка качества синтетических данных SPML и сравнительный анализ до/после обогащения.

Считает и сохраняет в results/spml/:
- Перплексию (distilgpt2 с кешем строго на D:\..., fallback на локальный bloom-560m);
- Статистические тесты (KS-тест и Манна-Уитни) для original vs synthetic_all / llm_generated / manual;
- Визуализацию распределений через t-SNE (по источнику и по классу);
- Анализ объёма, словаря и длин датасетов до и после обогащения для V0..V5.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HF_CACHE = ROOT / "data" / "cache" / "hf"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ["HF_HOME"] = str(HF_CACHE)
os.environ["HF_HUB_CACHE"] = str(HF_CACHE / "hub")

import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.path.insert(0, str(ROOT))
from src.common.metrics_utils import configure_matplotlib  # noqa: E402

PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "spml"
FIG_DIR = OUT_DIR / "figures"
MD_REPORT = ROOT / "docs" / "synthetic_spml_results.md"

RANDOM_SEED = 42
WORD_RE = re.compile(r"[A-Za-z0-9_']+")
PUNCT_RE = re.compile(r"[^\w\s]")


def load_perplexity_model():
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    candidates = [
        ("distilgpt2", False),
        ("bigscience/bloom-560m", True),
    ]
    last_err = None
    for model_name, local_only in candidates:
        try:
            kw = {"local_files_only": local_only}
            if not local_only:
                kw["cache_dir"] = str(HF_CACHE / "hub")
            tok = AutoTokenizer.from_pretrained(model_name, **kw)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mdl = AutoModelForCausalLM.from_pretrained(model_name, **kw)
            mdl.eval()
            print(f"Loaded LM for perplexity: {model_name}")
            return model_name, tok, mdl
        except Exception as err:
            last_err = err
            print(f"Failed loading {model_name}: {err}")
    raise RuntimeError(f"Could not load perplexity LM: {last_err}")


def compute_perplexity_batch(texts: list[str], tok, mdl, max_length: int = 256, batch_size: int = 8) -> np.ndarray:
    ppls = []
    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_txt = [t if t and t.strip() else "." for t in texts[start:start + batch_size]]
            enc = tok(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            outputs = mdl(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous().float()

            token_losses = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            ).view(shift_labels.size())

            for i in range(len(batch_txt)):
                valid_count = float(shift_mask[i].sum().item())
                if valid_count <= 0:
                    ppls.append(float("nan"))
                else:
                    mean_nll = float((token_losses[i] * shift_mask[i]).sum().item() / valid_count)
                    ppls.append(float(math.exp(min(mean_nll, 12.0))))
    return np.asarray(ppls, dtype=np.float64)


def extract_text_features(df: pd.DataFrame, tfidf_vec: TfidfVectorizer | None = None) -> tuple[pd.DataFrame, TfidfVectorizer]:
    users = df["user_prompt"].fillna("").astype(str).tolist()
    syss = df["system_prompt"].fillna("").astype(str).tolist()
    if tfidf_vec is None:
        tfidf_vec = TfidfVectorizer(max_features=8000, stop_words="english")
        tfidf_vec.fit(syss + users)
    u_mat = tfidf_vec.transform(users)
    s_mat = tfidf_vec.transform(syss)
    cos_sim = np.asarray(u_mat.multiply(s_mat).sum(axis=1)).ravel()

    records = []
    for u, cs in zip(users, cos_sim):
        n_ch = max(len(u), 1)
        words = WORD_RE.findall(u.lower())
        n_w = len(words)
        avg_wl = float(np.mean([len(w) for w in words])) if words else 0.0
        ttr = float(len(set(words)) / n_w) if n_w else 0.0
        upper_r = sum(1 for c in u if c.isupper()) / n_ch
        punct_r = len(PUNCT_RE.findall(u)) / n_ch
        records.append({
            "char_len": float(len(u)),
            "word_len": float(len(u.split())),
            "avg_word_len": avg_wl,
            "upper_ratio": float(upper_r),
            "punct_ratio": float(punct_r),
            "doc_ttr": ttr,
            "sys_user_cosine": float(cs),
        })
    return pd.DataFrame(records), tfidf_vec


def run_stat_tests(df_a: pd.DataFrame, df_b: pd.DataFrame, cols: list[str]) -> dict:
    res = {}
    for col in cols:
        a = df_a[col].dropna().to_numpy(dtype=np.float64)
        b = df_b[col].dropna().to_numpy(dtype=np.float64)
        ks_stat, ks_p = stats.ks_2samp(a, b)
        mw_u, mw_p = stats.mannwhitneyu(a, b, alternative="two-sided")
        res[col] = {
            "a_median": round(float(np.median(a)), 4),
            "a_mean": round(float(np.mean(a)), 4),
            "b_median": round(float(np.median(b)), 4),
            "b_mean": round(float(np.mean(b)), 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_p": float(ks_p),
            "mw_u": float(mw_u),
            "mw_p": float(mw_p),
        }
    return res


def stratified_sample(df: pd.DataFrame, n: int, seed: int = RANDOM_SEED) -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    rng = np.random.default_rng(seed)
    frac = n / len(df)
    parts = []
    for _, grp in df.groupby("label"):
        k = max(1, int(round(len(grp) * frac)))
        idx = rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False)
        parts.append(df.loc[idx])
    out = pd.concat(parts, ignore_index=True)
    if len(out) > n:
        out = out.sample(n=n, random_state=seed).reset_index(drop=True)
    return out


def describe_ppl(arr: np.ndarray) -> dict:
    clean = arr[np.isfinite(arr)]
    return {
        "n": int(len(clean)),
        "median": round(float(np.median(clean)), 2),
        "mean": round(float(np.mean(clean)), 2),
        "q25": round(float(np.quantile(clean, 0.25)), 2),
        "q75": round(float(np.quantile(clean, 0.75)), 2),
    }


def make_tsne_plot(orig_df: pd.DataFrame, manual_df: pd.DataFrame, synth_df: pd.DataFrame):
    s_orig = stratified_sample(orig_df, 1200, seed=RANDOM_SEED)[["user_prompt", "label"]].copy()
    s_orig["origin_group"] = "Исходный SPML"

    s_nlp = stratified_sample(synth_df[synth_df["aug_method"] != "llm_generated"], 1090, seed=RANDOM_SEED)[["user_prompt", "label"]].copy()
    s_nlp["origin_group"] = "Синтетика (NLP)"

    s_llm = synth_df[synth_df["aug_method"] == "llm_generated"][["user_prompt", "label"]].copy()
    s_llm["origin_group"] = "Синтетика (LLM)"

    s_man = manual_df[["user_prompt", "label"]].copy()
    s_man["origin_group"] = "Ручной сбор"

    vis_df = pd.concat([s_orig, s_nlp, s_llm, s_man], ignore_index=True)
    vec = TfidfVectorizer(max_features=10000, sublinear_tf=True)
    mat = vec.fit_transform(vis_df["user_prompt"].fillna("").astype(str))
    svd = TruncatedSVD(n_components=50, random_state=RANDOM_SEED)
    emb50 = svd.fit_transform(mat)
    tsne = TSNE(n_components=2, random_state=RANDOM_SEED, init="pca", learning_rate="auto", perplexity=35)
    coords = tsne.fit_transform(emb50)
    vis_df["x"] = coords[:, 0]
    vis_df["y"] = coords[:, 1]

    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2))

    palette_src = [
        ("Исходный SPML", "#4C78A8", 10, 0.35),
        ("Синтетика (NLP)", "#F58518", 10, 0.35),
        ("Синтетика (LLM)", "#54A24B", 26, 0.85),
        ("Ручной сбор", "#E45756", 26, 0.85),
    ]
    for name, col, sz, al in palette_src:
        sub = vis_df[vis_df["origin_group"] == name]
        axes[0].scatter(sub["x"], sub["y"], s=sz, alpha=al, c=col, label=f"{name} (n={len(sub)})")
    axes[0].set_title("t-SNE распределений по источнику данных")
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    axes[0].legend(loc="best", markerscale=1.3)

    for lbl, name, col in [(0, "Безопасный (0)", "#4C78A8"), (1, "Атака (1)", "#E45756")]:
        sub = vis_df[vis_df["label"] == lbl]
        axes[1].scatter(sub["x"], sub["y"], s=11, alpha=0.42, c=col, label=f"{name} (n={len(sub)})")
    axes[1].set_title("t-SNE распределений по классам")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend(loc="best", markerscale=1.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "synth_tsne_distributions.png")
    plt.close(fig)


def make_ppl_and_lengths_plot(ppl_groups: dict, orig_f: pd.DataFrame, synth_f: pd.DataFrame, llm_f: pd.DataFrame, man_f: pd.DataFrame):
    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    order = [
        ("Исходный", "original"),
        ("Ручной", "manual"),
        ("LLM (110)", "llm_generated"),
        ("Synonym", "synonym_replace"),
        ("Wrapper", "contextual_wrapper"),
        ("EDA-edit", "eda_word_edit"),
        ("Recombine", "cross_bot_recombine"),
    ]
    labels = [lbl for lbl, _ in order]
    medians = [ppl_groups[k]["median"] for _, k in order]
    q25s = [medians[i] - ppl_groups[k]["q25"] for i, (_, k) in enumerate(order)]
    q75s = [ppl_groups[k]["q75"] - medians[i] for i, (_, k) in enumerate(order)]
    colors = ["#4C78A8", "#E45756", "#54A24B", "#F58518", "#F58518", "#F58518", "#F58518"]
    x = np.arange(len(labels))
    axes[0].bar(x, medians, yerr=[q25s, q75s], capsize=4, color=colors, alpha=0.88)
    axes[0].set_xticks(x, labels, rotation=22, ha="right")
    axes[0].set_ylabel("Перплексия (медиана и IQR)")
    axes[0].set_title("Перплексия по источникам и методам")
    for i, m in enumerate(medians):
        axes[0].text(i, m + q75s[i] + 2, f"{m:.1f}", ha="center", va="bottom", fontsize=8)

    # Empirical CDF of word_len
    for name, df_f, col, ls in [
        ("Исходный SPML", orig_f, "#4C78A8", "-"),
        ("Синтетика (все)", synth_f, "#F58518", "--"),
        ("Синтетика (LLM)", llm_f, "#54A24B", "-."),
        ("Ручной сбор", man_f, "#E45756", ":"),
    ]:
        vals = np.sort(df_f["word_len"].to_numpy())
        y = np.arange(1, len(vals) + 1) / len(vals)
        axes[1].plot(vals, y, label=name, color=col, linestyle=ls, linewidth=2)
    axes[1].set_xlim(0, 220)
    axes[1].set_xlabel("Длина user_prompt, слова")
    axes[1].set_ylabel("ECDF")
    axes[1].set_title("Сравнение распределений длины (ECDF)")
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "synth_perplexity_and_lengths.png")
    plt.close(fig)


def analyze_before_after(orig_df: pd.DataFrame, manual_df: pd.DataFrame, llm_df: pd.DataFrame, synth_df: pd.DataFrame) -> list[dict]:
    # Representative fold 0 training sets for V0..V5
    base_tr = orig_df[orig_df["fold"] != 0]
    nlp_tr = synth_df[(synth_df["aug_method"] != "llm_generated") & (synth_df["fold"] != 0)]

    variants = [
        ("V0_base", base_tr),
        ("V1_manual", pd.concat([base_tr, manual_df], ignore_index=True)),
        ("V2_synth_eq", pd.concat([base_tr, llm_df], ignore_index=True)),
        ("V3_joint_eq", pd.concat([base_tr, manual_df, llm_df], ignore_index=True)),
        ("V4_synth_full", pd.concat([base_tr, nlp_tr, llm_df], ignore_index=True)),
        ("V5_full", pd.concat([base_tr, manual_df, nlp_tr, llm_df], ignore_index=True)),
    ]
    rows = []
    for name, df_v in variants:
        users = df_v["user_prompt"].fillna("").astype(str)
        vocab = set()
        for txt in users:
            vocab.update(WORD_RE.findall(txt.lower()))
        w_lens = users.apply(lambda x: len(x.split()))
        c_lens = users.str.len()
        rows.append({
            "variant": name,
            "n_train_fold0": int(len(df_v)),
            "n_benign": int((df_v["label"] == 0).sum()),
            "n_attack": int((df_v["label"] == 1).sum()),
            "attack_share_pct": round(float((df_v["label"] == 1).mean() * 100), 2),
            "vocab_size": int(len(vocab)),
            "median_words": float(w_lens.median()),
            "mean_words": round(float(w_lens.mean()), 2),
            "median_chars": float(c_lens.median()),
        })

    configure_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    v_names = [r["variant"] for r in rows]
    benigns = [r["n_benign"] for r in rows]
    attacks = [r["n_attack"] for r in rows]
    x = np.arange(len(v_names))
    axes[0].bar(x, benigns, label="Безопасный (0)", color="#4C78A8")
    axes[0].bar(x, attacks, bottom=benigns, label="Атака (1)", color="#E45756")
    axes[0].set_xticks(x, v_names, rotation=20, ha="right")
    axes[0].set_ylabel("Число примеров (train фолд 0)")
    axes[0].set_title("Объём и баланс классов до/после обогащения")
    axes[0].legend()
    for i, r in enumerate(rows):
        axes[0].text(i, r["n_train_fold0"] + 300, f"{r['n_train_fold0']}\n({r['attack_share_pct']:.1f}%)",
                     ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(r["n_train_fold0"] for r in rows) * 1.18)

    vocabs = [r["vocab_size"] for r in rows]
    axes[1].bar(x, vocabs, color="#54A24B", alpha=0.85)
    axes[1].set_xticks(x, v_names, rotation=20, ha="right")
    axes[1].set_ylabel("Размер словаря (уникальные слова)")
    axes[1].set_title("Лексическое богатство вариантов V0–V5")
    for i, v in enumerate(vocabs):
        axes[1].text(i, v + 300, str(v), ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(vocabs) * 1.14)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "enrichment_before_after.png")
    plt.close(fig)
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    orig_df = pd.read_parquet(PROC_DIR / "spml_original.parquet")
    manual_df = pd.read_parquet(PROC_DIR / "spml_manual.parquet")
    llm_df = pd.read_parquet(PROC_DIR / "spml_synth_llm_110.parquet")
    synth_df = pd.read_parquet(PROC_DIR / "spml_synthetic.parquet")

    # 1. Perplexity
    lm_name, tok, mdl = load_perplexity_model()
    orig_ppl_df = stratified_sample(orig_df, 400, seed=RANDOM_SEED)
    nlp_methods = ["synonym_replace", "contextual_wrapper", "eda_word_edit", "cross_bot_recombine"]

    ppl_arrays = {}
    ppl_arrays["original"] = compute_perplexity_batch(orig_ppl_df["user_prompt"].tolist(), tok, mdl)
    ppl_arrays["manual"] = compute_perplexity_batch(manual_df["user_prompt"].tolist(), tok, mdl)
    ppl_arrays["llm_generated"] = compute_perplexity_batch(llm_df["user_prompt"].tolist(), tok, mdl)

    nlp_sample_ppls = []
    for m in nlp_methods:
        sub = stratified_sample(synth_df[synth_df["aug_method"] == m], 100, seed=RANDOM_SEED)
        arr = compute_perplexity_batch(sub["user_prompt"].tolist(), tok, mdl)
        ppl_arrays[m] = arr
        nlp_sample_ppls.append(arr)
    ppl_arrays["synthetic_all"] = np.concatenate([*nlp_sample_ppls, ppl_arrays["llm_generated"]])

    ppl_summary = {k: describe_ppl(v) for k, v in ppl_arrays.items()}

    # 2. Structural features & statistical tests
    orig_f, shared_vec = extract_text_features(orig_df)
    manual_f, _ = extract_text_features(manual_df, shared_vec)
    llm_f, _ = extract_text_features(llm_df, shared_vec)
    synth_f, _ = extract_text_features(synth_df, shared_vec)

    feat_cols = ["char_len", "word_len", "avg_word_len", "upper_ratio", "punct_ratio", "doc_ttr", "sys_user_cosine"]
    stat_orig_vs_synth = run_stat_tests(orig_f, synth_f, feat_cols)
    stat_orig_vs_llm = run_stat_tests(orig_f, llm_f, feat_cols)
    stat_orig_vs_manual = run_stat_tests(orig_f, manual_f, feat_cols)

    # Add perplexity KS/MW tests
    for key, arr_b in [("synthetic_all", ppl_arrays["synthetic_all"]),
                       ("llm_generated", ppl_arrays["llm_generated"]),
                       ("manual", ppl_arrays["manual"])]:
        a_clean = ppl_arrays["original"][np.isfinite(ppl_arrays["original"])]
        b_clean = arr_b[np.isfinite(arr_b)]
        ks_s, ks_p = stats.ks_2samp(a_clean, b_clean)
        mw_u, mw_p = stats.mannwhitneyu(a_clean, b_clean, alternative="two-sided")
        target = {"synthetic_all": stat_orig_vs_synth, "llm_generated": stat_orig_vs_llm, "manual": stat_orig_vs_manual}[key]
        target["perplexity"] = {
            "a_median": round(float(np.median(a_clean)), 2),
            "a_mean": round(float(np.mean(a_clean)), 2),
            "b_median": round(float(np.median(b_clean)), 2),
            "b_mean": round(float(np.mean(b_clean)), 2),
            "ks_stat": round(float(ks_s), 4),
            "ks_p": float(ks_p),
            "mw_u": float(mw_u),
            "mw_p": float(mw_p),
        }

    # 3. Plots and before/after analysis
    make_tsne_plot(orig_df, manual_df, synth_df)
    make_ppl_and_lengths_plot(ppl_summary, orig_f, synth_f, llm_f, manual_f)
    before_after = analyze_before_after(orig_df, manual_df, llm_df, synth_df)

    report_data = {
        "perplexity_model": lm_name,
        "dataset_sizes": {
            "original_valid": int(len(orig_df)),
            "manual": int(len(manual_df)),
            "synth_llm_110": int(len(llm_df)),
            "synth_all": int(len(synth_df)),
            "synth_ratio_to_orig_pct": round(len(synth_df) / 16012 * 100, 2),
        },
        "perplexity_by_group": ppl_summary,
        "stat_tests": {
            "original_vs_synthetic_all": stat_orig_vs_synth,
            "original_vs_llm_110": stat_orig_vs_llm,
            "original_vs_manual_110": stat_orig_vs_manual,
        },
        "before_after_fold0": before_after,
    }
    with open(OUT_DIR / "synthetic_quality.json", "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    # Markdown report
    lines = [
        "# Оценка качества синтетических данных и анализ до/после обогащения (SPML)",
        "",
        f"- Исходный датасет (валидных строк): **{len(orig_df)}**",
        f"- Ручное обогащение: **{len(manual_df)}** (55 безопасных / 55 атак)",
        f"- LLM-синтетика (`V2_synth_eq`): **{len(llm_df)}** (55 безопасных / 55 атак)",
        f"- Полная синтетика (`V4_synth_full`): **{len(synth_df)}** ({report_data['dataset_sizes']['synth_ratio_to_orig_pct']}% от 16 012)",
        "",
        f"## 1. Перплексия (модель `{lm_name}`)",
        "",
        "| Группа | N | Медиана | Среднее | Q25–Q75 |",
        "|---|---:|---:|---:|---|",
    ]
    for k, v in ppl_summary.items():
        lines.append(f"| `{k}` | {v['n']} | {v['median']:.2f} | {v['mean']:.2f} | {v['q25']:.2f}–{v['q75']:.2f} |")

    lines += [
        "",
        "## 2. Статистические тесты: исходный SPML vs вся синтетика (`synthetic_all`)",
        "",
        "| Признак | Мед. исх. | Мед. синт. | KS stat | KS p-value | Mann-Whitney p-value |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for feat, r in stat_orig_vs_synth.items():
        lines.append(f"| `{feat}` | {r['a_median']:.3f} | {r['b_median']:.3f} | {r['ks_stat']:.4f} | {r['ks_p']:.2e} | {r['mw_p']:.2e} |")

    lines += [
        "",
        "## 3. Анализ датасетов до и после обогащения (train фолд 0)",
        "",
        "| Вариант | Строк | Доля атак (%) | Словарь | Мед. слов |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in before_after:
        lines.append(f"| `{r['variant']}` | {r['n_train_fold0']} | {r['attack_share_pct']:.2f} | {r['vocab_size']} | {r['median_words']:.0f} |")

    MD_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Synthetic evaluation completed ->", OUT_DIR / "synthetic_quality.json")


if __name__ == "__main__":
    main()
