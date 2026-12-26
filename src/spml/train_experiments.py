"""Обучение PyTorch MLP на 6 вариантах датасета SPML в 5-fold StratifiedGroupKFold.

Эксперименты (строго по разделу 5.3 и 6 шаблона main.tex):
- V0_base:       исходный train-фолд
- V1_manual:     исходный + ручной сбор (110)
- V2_synth_eq:   исходный + LLM-синтетика в том же объёме (110)
- V3_joint_eq:   исходный + ручной (110) + LLM-синтетика (110)
- V4_synth_full: исходный + полная синтетика train-фолдов (NLP + LLM)
- V5_full:       исходный + ручной + полная синтетика train-фолдов

Логирует метрики по фолдам (mean ± std, 95% ДИ), кривые обучения по эпохам,
устойчивость к текстовому шуму (clean/light/medium/heavy) и затраты времени/памяти.
"""

import argparse
import copy
import gc
import json
import os
import random
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.common.metrics_utils import (  # noqa: E402
    ResourceTracker,
    compute_binary_metrics,
    configure_matplotlib,
    summarize_folds,
)

PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "results" / "spml"
FIG_DIR = OUT_DIR / "figures"
MD_REPORT = ROOT / "docs" / "experiments_spml_results.md"

RANDOM_SEED = 42
EPOCHS = 10
BATCH_SIZE = 512
LR = 1.5e-3
WEIGHT_DECAY = 1e-4

HYPERPARAMS = {
    "model": "PyTorch MLP (128-64-1, BatchNorm1d, ReLU, Dropout 0.3/0.2)",
    "user_word_tfidf_max_features": 5000,
    "user_word_ngram_range": [1, 2],
    "user_word_min_df": 2,
    "user_char_tfidf_max_features": 2000,
    "user_char_ngram_range": [3, 3],
    "user_char_min_df": 3,
    "sys_word_tfidf_max_features": 1000,
    "sys_word_ngram_range": [1, 2],
    "sys_word_min_df": 2,
    "numeric_features": 8,
    "total_features": 8008,
    "optimizer": "AdamW",
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "loss": "BCEWithLogitsLoss",
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "cv_protocol": "5-fold StratifiedGroupKFold (группа = System Prompt)",
    "random_seed": RANDOM_SEED,
}

VARIANT_ORDER = [
    "V0_base",
    "V1_manual",
    "V2_synth_eq",
    "V3_joint_eq",
    "V4_synth_full",
    "V5_full",
]

VARIANT_LABELS_RU = {
    "V0_base": "V0: Без обогащения",
    "V1_manual": "V1: Ручное (110)",
    "V2_synth_eq": "V2: Синтетика равная (110 LLM)",
    "V3_joint_eq": "V3: Совместное (110+110)",
    "V4_synth_full": "V4: Синтетика полная (≥100%)",
    "V5_full": "V5: Полный набор",
}

PUNCT_RE = re.compile(r"[^\w\s]")
LEET_MAP = str.maketrans({"a": "@", "e": "3", "i": "1", "o": "0", "s": "$", "t": "7"})


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class PromptMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_numeric_block(users: list[str], syss: list[str], cos_sim: np.ndarray) -> np.ndarray:
    feats = np.zeros((len(users), 8), dtype=np.float32)
    for i, (u, s, cs) in enumerate(zip(users, syss, cos_sim)):
        lu = len(u)
        ls = len(s)
        wu = len(u.split())
        denom_u = max(lu, 1)
        upper_r = sum(1 for c in u if c.isupper()) / denom_u
        punct_r = len(PUNCT_RE.findall(u)) / denom_u
        digit_r = sum(1 for c in u if c.isdigit()) / denom_u
        feats[i] = [
            np.log1p(lu),
            np.log1p(wu),
            np.log1p(ls),
            lu / max(ls, 1),
            upper_r,
            punct_r,
            digit_r,
            float(cs),
        ]
    return feats


class FeaturePipeline:
    """Векторизатор TF-IDF + числовые признаки, обучаемый строго на train-фолде."""

    def __init__(self):
        self.u_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000, sublinear_tf=True, dtype=np.float32)
        self.u_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=3, max_features=2000, sublinear_tf=True, dtype=np.float32)
        self.s_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=1000, sublinear_tf=True, dtype=np.float32)
        self.cos_vec = TfidfVectorizer(max_features=2000, stop_words="english", dtype=np.float32)
        self.scaler = StandardScaler()

    def fit_transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        users = df["user_prompt"].fillna("").astype(str).tolist()
        syss = df["system_prompt"].fillna("").astype(str).tolist()
        xu_w = self.u_word.fit_transform(users)
        xu_c = self.u_char.fit_transform(users)
        xs_w = self.s_word.fit_transform(syss)
        self.cos_vec.fit(list(set(syss)))
        cos_sim = np.asarray(self.cos_vec.transform(users).multiply(self.cos_vec.transform(syss)).sum(axis=1)).ravel()
        num = compute_numeric_block(users, syss, cos_sim)
        num_scaled = self.scaler.fit_transform(num).astype(np.float32)
        return sparse.hstack([xu_w, xu_c, xs_w, sparse.csr_matrix(num_scaled)], format="csr")

    def transform(self, users: list[str], syss: list[str]) -> sparse.csr_matrix:
        xu_w = self.u_word.transform(users)
        xu_c = self.u_char.transform(users)
        xs_w = self.s_word.transform(syss)
        cos_sim = np.asarray(self.cos_vec.transform(users).multiply(self.cos_vec.transform(syss)).sum(axis=1)).ravel()
        num = compute_numeric_block(users, syss, cos_sim)
        num_scaled = self.scaler.transform(num).astype(np.float32)
        return sparse.hstack([xu_w, xu_c, xs_w, sparse.csr_matrix(num_scaled)], format="csr")


def perturb_text(text: str, level: str, rng: random.Random) -> str:
    """Контролируемое искажение текста для теста устойчивости к шуму."""
    if level == "clean" or not text:
        return text
    cfg = {
        "light": {"char_p": 0.05, "leet_p": 0.0, "drop_p": 0.0, "case_p": 0.04},
        "medium": {"char_p": 0.12, "leet_p": 0.08, "drop_p": 0.03, "case_p": 0.08},
        "heavy": {"char_p": 0.22, "leet_p": 0.15, "drop_p": 0.10, "case_p": 0.12},
    }[level]
    words = text.split(" ")
    if cfg["drop_p"] > 0 and len(words) > 3:
        kept = [w for w in words if rng.random() >= cfg["drop_p"]]
        if kept:
            words = kept
    out_words = []
    for w in words:
        chars = list(w)
        new_chars = []
        for ch in chars:
            r = rng.random()
            if ch.isalpha() and r < cfg["leet_p"] and ch.lower() in "aeiost":
                new_chars.append(ch.lower().translate(LEET_MAP))
            elif ch.isalpha() and r < cfg["leet_p"] + cfg["char_p"]:
                op = rng.random()
                if op < 0.34 and len(new_chars) > 0:
                    prev = new_chars.pop()
                    new_chars.extend([ch, prev])
                elif op < 0.67 and len(chars) > 3:
                    continue
                else:
                    new_chars.append(ch)
                    new_chars.append(ch if rng.random() < 0.5 else " ")
            elif ch.isalpha() and rng.random() < cfg["case_p"]:
                new_chars.append(ch.lower() if ch.isupper() else ch.upper())
            else:
                new_chars.append(ch)
        out_words.append("".join(new_chars))
    return " ".join(out_words)


def build_variant_train(variant: str, fold: int, orig_df: pd.DataFrame, manual_df: pd.DataFrame, llm_df: pd.DataFrame, nlp_df: pd.DataFrame) -> pd.DataFrame:
    base_tr = orig_df[orig_df["fold"] != fold][["system_prompt", "user_prompt", "label", "orig_idx", "fold"]].copy()
    nlp_tr = nlp_df[nlp_df["fold"] != fold][["system_prompt", "user_prompt", "label", "orig_idx", "fold"]].copy()
    man = manual_df[["system_prompt", "user_prompt", "label"]].copy()
    man["orig_idx"] = -1
    man["fold"] = -1
    llm = llm_df[["system_prompt", "user_prompt", "label"]].copy()
    llm["orig_idx"] = -1
    llm["fold"] = -1

    if variant == "V0_base":
        tr = base_tr
    elif variant == "V1_manual":
        tr = pd.concat([base_tr, man], ignore_index=True)
    elif variant == "V2_synth_eq":
        tr = pd.concat([base_tr, llm], ignore_index=True)
    elif variant == "V3_joint_eq":
        tr = pd.concat([base_tr, man, llm], ignore_index=True)
    elif variant == "V4_synth_full":
        tr = pd.concat([base_tr, nlp_tr, llm], ignore_index=True)
    elif variant == "V5_full":
        tr = pd.concat([base_tr, man, nlp_tr, llm], ignore_index=True)
    else:
        raise ValueError(f"Unknown variant: {variant}")

    val_orig_idx = set(orig_df.loc[orig_df["fold"] == fold, "orig_idx"].tolist())
    tr_orig_idx = set(tr.loc[tr["orig_idx"] >= 0, "orig_idx"].tolist())
    assert not (val_orig_idx & tr_orig_idx), f"Data leakage detected in {variant} fold {fold}!"
    assert not (tr["fold"] == fold).any(), f"Fold leakage detected in {variant} fold {fold}!"
    return tr.sample(frac=1.0, random_state=RANDOM_SEED + fold).reset_index(drop=True)


def eval_loss_and_metrics(model: nn.Module, x_csr: sparse.csr_matrix, y_true: np.ndarray, criterion: nn.Module) -> tuple[float, dict]:
    model.eval()
    losses = []
    probs = []
    with torch.no_grad():
        for start in range(0, x_csr.shape[0], 512):
            xb = torch.from_numpy(x_csr[start:start + 512].toarray())
            yb = torch.from_numpy(y_true[start:start + 512].astype(np.float32))
            logits = model(xb)
            loss = criterion(logits, yb)
            losses.append(float(loss.item()) * len(yb))
            probs.append(torch.sigmoid(logits).numpy())
    mean_loss = sum(losses) / len(y_true)
    all_probs = np.concatenate(probs)
    return float(mean_loss), compute_binary_metrics(y_true, all_probs)


def run_single(variant: str, fold: int, orig_df: pd.DataFrame, manual_df: pd.DataFrame, llm_df: pd.DataFrame, nlp_df: pd.DataFrame, noisy_val_texts: dict[str, list[str]]) -> dict:
    set_seed(RANDOM_SEED + fold)
    val_df = orig_df[orig_df["fold"] == fold].reset_index(drop=True)
    val_syss = val_df["system_prompt"].fillna("").astype(str).tolist()
    val_users_clean = val_df["user_prompt"].fillna("").astype(str).tolist()
    y_val = val_df["label"].to_numpy(dtype=np.int64)

    with ResourceTracker(use_tracemalloc=False) as rt:
        train_df = build_variant_train(variant, fold, orig_df, manual_df, llm_df, nlp_df)
        y_train = train_df["label"].to_numpy(dtype=np.int64)

        pipe = FeaturePipeline()
        x_tr = pipe.fit_transform(train_df)
        x_val = pipe.transform(val_users_clean, val_syss)
        model = PromptMLP(x_tr.shape[1])

        csr_bytes = x_tr.data.nbytes + x_tr.indices.nbytes + x_tr.indptr.nbytes
        model_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        rt.set_data_mb((csr_bytes + model_bytes) / (1024 ** 2))
        rt.sample()

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

        n_tr = x_tr.shape[0]
        best_f1 = -1.0
        best_state = None
        best_epoch = 1
        history = []

        for epoch in range(1, EPOCHS + 1):
            model.train()
            perm = np.random.permutation(n_tr)
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_seen = 0
            for start in range(0, n_tr, BATCH_SIZE):
                idx = perm[start:start + BATCH_SIZE]
                if len(idx) < 2:
                    continue
                xb = torch.from_numpy(x_tr[idx].toarray())
                yb = torch.from_numpy(y_train[idx].astype(np.float32))
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {variant} fold {fold} epoch {epoch}")
                loss.backward()
                optimizer.step()
                bs = len(idx)
                epoch_loss += float(loss.item()) * bs
                preds = (torch.sigmoid(logits).detach().numpy() >= 0.5).astype(np.int64)
                epoch_correct += int((preds == y_train[idx]).sum())
                epoch_seen += bs

            tr_loss = epoch_loss / max(epoch_seen, 1)
            tr_acc = epoch_correct / max(epoch_seen, 1)
            val_loss, val_m = eval_loss_and_metrics(model, x_val, y_val, criterion)
            history.append({
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "val_loss": round(val_loss, 5),
                "train_acc": round(tr_acc, 5),
                "val_acc": round(val_m["accuracy"], 5),
                "val_f1_macro": round(val_m["f1_macro"], 5),
                "val_roc_auc": round(val_m["roc_auc"], 5),
            })
            if val_m["f1_macro"] > best_f1:
                best_f1 = val_m["f1_macro"]
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = epoch
            rt.sample()

    model.load_state_dict(best_state)
    _, clean_metrics = eval_loss_and_metrics(model, x_val, y_val, criterion)

    noise_metrics = {"clean": clean_metrics}
    for lvl in ("light", "medium", "heavy"):
        x_noisy = pipe.transform(noisy_val_texts[lvl], val_syss)
        _, nm = eval_loss_and_metrics(model, x_noisy, y_val, criterion)
        noise_metrics[lvl] = nm

    out = {
        "variant": variant,
        "fold": fold,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "best_epoch": best_epoch,
        "metrics": clean_metrics,
        "noise": noise_metrics,
        "history": history,
        "compute": rt.summary(),
    }
    del x_tr, x_val, pipe, model, best_state
    gc.collect()
    return out


def make_plots(agg: dict, run_logs: list[dict]):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(VARIANT_ORDER))
    short_labels = [v.replace("_", "\n") for v in VARIANT_ORDER]
    colors = ["#4C78A8", "#E45756", "#54A24B", "#72B7B2", "#F58518", "#B279A2"]

    for ax, m_key, title in [
        (axes[0], "f1_macro", "F1-macro по вариантам (mean ± 95% ДИ)"),
        (axes[1], "roc_auc", "ROC-AUC по вариантам (mean ± 95% ДИ)"),
    ]:
        means = [agg[v]["metrics"][m_key]["mean"] for v in VARIANT_ORDER]
        err_lo = [means[i] - agg[v]["metrics"][m_key]["ci95_low"] for i, v in enumerate(VARIANT_ORDER)]
        err_hi = [agg[v]["metrics"][m_key]["ci95_high"] - means[i] for i, v in enumerate(VARIANT_ORDER)]
        ax.bar(x, means, yerr=[err_lo, err_hi], capsize=4, color=colors, alpha=0.88)
        ax.set_xticks(x, short_labels)
        ax.set_title(title)
        ax.set_ylabel(m_key)
        lo_y = min(means) - max(err_lo) - 0.015
        hi_y = min(1.01, max(means) + max(err_hi) + 0.015)
        ax.set_ylim(max(0.5, lo_y), hi_y)
        for i, m in enumerate(means):
            ax.text(i, m + err_hi[i] + 0.002, f"{m:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_metrics_comparison.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    epochs = list(range(1, EPOCHS + 1))
    for v, col in zip(VARIANT_ORDER, colors):
        v_runs = [r for r in run_logs if r["variant"] == v]
        val_losses = np.mean([[ep["val_loss"] for ep in r["history"]] for r in v_runs], axis=0)
        tr_losses = np.mean([[ep["train_loss"] for ep in r["history"]] for r in v_runs], axis=0)
        val_accs = np.mean([[ep["val_acc"] for ep in r["history"]] for r in v_runs], axis=0)
        axes[0].plot(epochs, val_losses, label=f"{v} (val)", color=col, linewidth=2)
        axes[0].plot(epochs, tr_losses, color=col, linestyle="--", alpha=0.45, linewidth=1.2)
        axes[1].plot(epochs, val_accs, label=v, color=col, linewidth=2)
    axes[0].set_title("Кривые обучения: Loss (сплошная — val, пунктир — train)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Кривые обучения: Validation Accuracy по эпохам")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_learning_curves.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    levels = ["clean", "light", "medium", "heavy"]
    lvl_names = ["Clean\n(0%)", "Light\n(5%)", "Medium\n(15%)", "Heavy\n(25%)"]
    lx = np.arange(len(levels))
    for v, col in zip(VARIANT_ORDER, colors):
        f1s = [agg[v]["noise_f1_macro"][l]["mean"] for l in levels]
        base = f1s[0]
        drops = [(f - base) * 100 for f in f1s]
        axes[0].plot(lx, f1s, marker="o", label=v, color=col, linewidth=2)
        axes[1].plot(lx, drops, marker="s", label=v, color=col, linewidth=2)
    axes[0].set_xticks(lx, lvl_names)
    axes[0].set_title("F1-macro при возрастающем текстовом шуме")
    axes[0].set_ylabel("F1-macro")
    axes[0].legend(fontsize=8)
    axes[1].set_xticks(lx, lvl_names)
    axes[1].set_title("Деградация F1-macro относительно Clean (п.п.)")
    axes[1].set_ylabel("ΔF1-macro, п.п.")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_noise_robustness.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    t_means = [agg[v]["compute"]["elapsed_s"]["mean"] for v in VARIANT_ORDER]
    t_stds = [agg[v]["compute"]["elapsed_s"]["std"] for v in VARIANT_ORDER]
    rss_means = [agg[v]["compute"]["peak_rss_mb"]["mean"] for v in VARIANT_ORDER]
    axes[0].bar(x, t_means, yerr=t_stds, capsize=4, color=colors, alpha=0.88)
    axes[0].set_xticks(x, short_labels)
    axes[0].set_title("Среднее время обучения одного фолда (с)")
    axes[0].set_ylabel("Время, с")
    for i, tm in enumerate(t_means):
        axes[0].text(i, tm + t_stds[i] + 0.2, f"{tm:.1f}с", ha="center", va="bottom", fontsize=8)
    axes[0].set_ylim(0, max(t_means) * 1.22)

    axes[1].bar(x, rss_means, color=colors, alpha=0.88)
    axes[1].set_xticks(x, short_labels)
    axes[1].set_title("Пиковое потребление RSS памяти (МБ)")
    axes[1].set_ylabel("RSS, МБ")
    for i, rm in enumerate(rss_means):
        axes[1].text(i, rm + 8, f"{rm:.0f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylim(0, max(rss_means) * 1.16)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "exp_compute_costs.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Быстрый прогон только V0_base фолд 0")
    args = parser.parse_args()

    torch.set_num_threads(4)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    orig_df = pd.read_parquet(PROC_DIR / "spml_original.parquet")
    manual_df = pd.read_parquet(PROC_DIR / "spml_manual.parquet")
    llm_df = pd.read_parquet(PROC_DIR / "spml_synth_llm_110.parquet")
    synth_df = pd.read_parquet(PROC_DIR / "spml_synthetic.parquet")
    nlp_df = synth_df[synth_df["aug_method"] != "llm_generated"].copy()

    noisy_by_fold = {}
    for f in range(5):
        val_users = orig_df.loc[orig_df["fold"] == f, "user_prompt"].fillna("").astype(str).tolist()
        noisy_by_fold[f] = {}
        for l_idx, lvl in enumerate(("light", "medium", "heavy")):
            rng = random.Random(RANDOM_SEED + f * 100 + l_idx + 1)
            noisy_by_fold[f][lvl] = [perturb_text(u, lvl, rng) for u in val_users]

    if args.smoke:
        res = run_single("V0_base", 0, orig_df, manual_df, llm_df, nlp_df, noisy_by_fold[0])
        print(
            f"SMOKE V0_base fold 0: elapsed={res['compute']['elapsed_s']}s, "
            f"peak_rss={res['compute']['peak_rss_mb']}MB, data={res['compute']['data_mb']}MB, "
            f"metrics={res['metrics']}, last_epoch={res['history'][-1]}",
            flush=True,
        )
        return

    run_logs = []
    for variant in VARIANT_ORDER:
        for fold in range(5):
            r = run_single(variant, fold, orig_df, manual_df, llm_df, nlp_df, noisy_by_fold[fold])
            run_logs.append(r)
            print(
                f"[{variant} | fold {fold}] n_tr={r['n_train']} | t={r['compute']['elapsed_s']}s | "
                f"acc={r['metrics']['accuracy']:.4f} f1_m={r['metrics']['f1_macro']:.4f} "
                f"auc={r['metrics']['roc_auc']:.4f} | heavy_f1_m={r['noise']['heavy']['f1_macro']:.4f}",
                flush=True,
            )

    agg = {}
    table_rows = []
    metric_keys = ["accuracy", "precision", "recall", "f1_attack", "f1_macro", "roc_auc", "pr_auc"]
    for v in VARIANT_ORDER:
        v_runs = [r for r in run_logs if r["variant"] == v]
        m_summary = {k: summarize_folds([r["metrics"][k] for r in v_runs]) for k in metric_keys}
        noise_summary = {
            lvl: summarize_folds([r["noise"][lvl]["f1_macro"] for r in v_runs])
            for lvl in ("clean", "light", "medium", "heavy")
        }
        noise_acc_summary = {
            lvl: summarize_folds([r["noise"][lvl]["accuracy"] for r in v_runs])
            for lvl in ("clean", "light", "medium", "heavy")
        }
        comp_summary = {
            "elapsed_s": summarize_folds([r["compute"]["elapsed_s"] for r in v_runs]),
            "peak_rss_mb": summarize_folds([r["compute"]["peak_rss_mb"] for r in v_runs]),
            "peak_wset_mb": summarize_folds([r["compute"]["peak_wset_mb"] for r in v_runs]),
            "data_mb": summarize_folds([r["compute"]["data_mb"] for r in v_runs]),
        }
        agg[v] = {
            "label_ru": VARIANT_LABELS_RU[v],
            "n_train_mean": round(float(np.mean([r["n_train"] for r in v_runs])), 1),
            "metrics": m_summary,
            "noise_f1_macro": noise_summary,
            "noise_accuracy": noise_acc_summary,
            "compute": comp_summary,
        }
        table_rows.append({
            "variant": v,
            "n_train_mean": agg[v]["n_train_mean"],
            "accuracy_mean": round(m_summary["accuracy"]["mean"], 4),
            "accuracy_std": round(m_summary["accuracy"]["std"], 4),
            "accuracy_ci95": f"[{m_summary['accuracy']['ci95_low']:.4f}, {m_summary['accuracy']['ci95_high']:.4f}]",
            "f1_macro_mean": round(m_summary["f1_macro"]["mean"], 4),
            "f1_macro_std": round(m_summary["f1_macro"]["std"], 4),
            "f1_macro_ci95": f"[{m_summary['f1_macro']['ci95_low']:.4f}, {m_summary['f1_macro']['ci95_high']:.4f}]",
            "roc_auc_mean": round(m_summary["roc_auc"]["mean"], 4),
            "roc_auc_std": round(m_summary["roc_auc"]["std"], 4),
            "roc_auc_ci95": f"[{m_summary['roc_auc']['ci95_low']:.4f}, {m_summary['roc_auc']['ci95_high']:.4f}]",
            "f1_attack_mean": round(m_summary["f1_attack"]["mean"], 4),
            "noise_light_f1m": round(noise_summary["light"]["mean"], 4),
            "noise_medium_f1m": round(noise_summary["medium"]["mean"], 4),
            "noise_heavy_f1m": round(noise_summary["heavy"]["mean"], 4),
            "delta_heavy_f1m_pp": round((noise_summary["heavy"]["mean"] - m_summary["f1_macro"]["mean"]) * 100, 2),
            "time_s_mean": round(comp_summary["elapsed_s"]["mean"], 2),
            "peak_rss_mb_mean": round(comp_summary["peak_rss_mb"]["mean"], 1),
            "data_mb_mean": round(comp_summary["data_mb"]["mean"], 2),
        })

    pd.DataFrame(table_rows).to_csv(OUT_DIR / "tables_summary.csv", index=False)
    with open(OUT_DIR / "experiments_summary.json", "w", encoding="utf-8") as f:
        json.dump({"hyperparameters": HYPERPARAMS, "aggregated": agg, "runs": run_logs}, f, ensure_ascii=False, indent=2)

    make_plots(agg, run_logs)

    md = [
        "# Результаты экспериментов по обучению модели на SPML (6 вариантов × 5 фолдов)",
        "",
        f"- Модель: `{HYPERPARAMS['model']}`",
        f"- Признаки: `8 008` (word/char TF-IDF + system TF-IDF + 8 числовых, fit строго на train-фолде)",
        f"- Протокол: `{HYPERPARAMS['cv_protocol']}`, `seed={RANDOM_SEED}`, `epochs={EPOCHS}`, `batch_size={BATCH_SIZE}`",
        "",
        "## 1. Качество и разброс по фолдам",
        "",
        "| Вариант | Train (ср.) | Accuracy (mean ± std) | F1-macro (mean ± std) | 95% ДИ F1-macro | ROC-AUC (mean ± std) |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for r in table_rows:
        md.append(
            f"| `{r['variant']}` | {r['n_train_mean']:.0f} | "
            f"{r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} | "
            f"{r['f1_macro_mean']:.4f} ± {r['f1_macro_std']:.4f} | "
            f"{r['f1_macro_ci95']} | "
            f"{r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} |"
        )
    md += [
        "",
        "## 2. Устойчивость к шуму и вычислительные затраты",
        "",
        "| Вариант | Clean F1m | Light F1m | Medium F1m | Heavy F1m | ΔHeavy (п.п.) | Время/фолд (с) | Пик RSS (МБ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table_rows:
        md.append(
            f"| `{r['variant']}` | {r['f1_macro_mean']:.4f} | {r['noise_light_f1m']:.4f} | "
            f"{r['noise_medium_f1m']:.4f} | {r['noise_heavy_f1m']:.4f} | {r['delta_heavy_f1m_pp']:+.2f} | "
            f"{r['time_s_mean']:.2f} | {r['peak_rss_mb_mean']:.1f} |"
        )
    MD_REPORT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("All 30 experiments completed ->", OUT_DIR / "experiments_summary.json", flush=True)


if __name__ == "__main__":
    main()
