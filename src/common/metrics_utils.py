"""Метрики, статистика по фолдам и настройки графиков."""

import math

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def summarize_folds(values) -> dict[str, float]:
    """Считает mean, sample std (ddof=1) и 95% доверительный интервал Стьюдента."""
    arr = np.asarray(list(values), dtype=np.float64)
    n = len(arr)
    mean = float(np.mean(arr)) if n else 0.0
    if n < 2:
        return {"mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean, "n": int(n)}
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    margin = t_crit * se
    return {
        "mean": mean,
        "std": std,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
        "n": int(n),
    }


def compute_binary_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """Считает стандартный набор метрик бинарной классификации."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp_prob = np.asarray(y_prob, dtype=np.float64)
    yp = (yp_prob >= threshold).astype(np.int64)
    metrics = {
        "accuracy": float(accuracy_score(yt, yp)),
        "precision": float(precision_score(yt, yp, zero_division=0)),
        "recall": float(recall_score(yt, yp, zero_division=0)),
        "f1_attack": float(f1_score(yt, yp, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(yt, yp, average="macro", zero_division=0)),
    }
    if len(np.unique(yt)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(yt, yp_prob))
        metrics["pr_auc"] = float(average_precision_score(yt, yp_prob))
    else:
        metrics["roc_auc"] = 0.0
        metrics["pr_auc"] = 0.0
    return metrics


def configure_matplotlib():
    """Устанавливает единый аккуратный стиль графиков для отчёта."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
