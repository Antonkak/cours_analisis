"""Общие функции расчёта метрик, статистики по фолдам, замера ресурсов и стиля графиков."""

import math
import time
import tracemalloc
from contextlib import ContextDecorator

import matplotlib.pyplot as plt
import numpy as np
import psutil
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


class ResourceTracker(ContextDecorator):
    """Замеряет wall-clock время, пиковую RSS/peak_wset и размер данных."""

    def __init__(self, use_tracemalloc: bool = False):
        self.process = psutil.Process()
        self.use_tracemalloc = use_tracemalloc
        self.start_time = 0.0
        self.rss_start_mb = 0.0
        self.peak_rss_mb = 0.0
        self.peak_wset_mb = 0.0
        self.rss_delta_mb = 0.0
        self.peak_tracemalloc_mb = 0.0
        self.data_mb = 0.0
        self.elapsed_s = 0.0
        self._started_tracemalloc = False

    def __enter__(self):
        if self.use_tracemalloc:
            if not tracemalloc.is_tracing():
                tracemalloc.start()
                self._started_tracemalloc = True
            else:
                tracemalloc.reset_peak()
        mem = self.process.memory_info()
        self.rss_start_mb = mem.rss / (1024 ** 2)
        self.peak_rss_mb = self.rss_start_mb
        self.peak_wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024 ** 2)
        self.start_time = time.perf_counter()
        return self

    def sample(self):
        """Фиксирует текущее значение RSS и пикового working set."""
        mem = self.process.memory_info()
        rss_mb = mem.rss / (1024 ** 2)
        if rss_mb > self.peak_rss_mb:
            self.peak_rss_mb = rss_mb
        wset_mb = getattr(mem, "peak_wset", mem.rss) / (1024 ** 2)
        if wset_mb > self.peak_wset_mb:
            self.peak_wset_mb = wset_mb

    def set_data_mb(self, data_mb: float):
        """Фиксирует объём признаков и модели в памяти (МБ)."""
        self.data_mb = float(data_mb)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.sample()
        self.elapsed_s = float(time.perf_counter() - self.start_time)
        if self.use_tracemalloc:
            _, peak_bytes = tracemalloc.get_traced_memory()
            self.peak_tracemalloc_mb = float(peak_bytes / (1024 ** 2))
            if self._started_tracemalloc:
                tracemalloc.stop()
        self.rss_delta_mb = float(max(0.0, self.peak_rss_mb - self.rss_start_mb))
        return False

    def summary(self) -> dict[str, float]:
        return {
            "elapsed_s": round(self.elapsed_s, 3),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "peak_wset_mb": round(self.peak_wset_mb, 2),
            "rss_delta_mb": round(self.rss_delta_mb, 2),
            "data_mb": round(self.data_mb, 2),
            "peak_tracemalloc_mb": round(self.peak_tracemalloc_mb, 2),
        }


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
