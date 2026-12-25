"""Разведочный анализ TurnBench — Dev Set (часть 2 docs/EDA.md).

Считает статистику разговоров, разметки, согласия трёх аннотаторов, пауз и звука, строит эталон
«конец реплики / пауза внутри реплики» и сохраняет сводку results/turns/eda_summary.json и графики.
Признаки звука кешируются в data/cache/turnbench/, поэтому повторный запуск быстрый.

Запуск: python src/turns/eda.py
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.common.metrics_utils import configure_matplotlib  # noqa: E402
from src.turns import audio, gold  # noqa: E402

OUT_DIR = ROOT / "results" / "turns"
FIG_DIR = OUT_DIR / "figures"
BLUE, RED, GRAY = "#4C78A8", "#E45756", "#9A9A9A"
FRAME_S = 0.1
TYPE_RU = {
    "Argumentative/Deliberative": "Спор, обсуждение", "Casual/Spontaneous": "Свободная беседа",
    "Task-Oriented/Transactional": "Решение задачи", "Instructional": "Объяснение",
    "Collaborative/Problem-Solving": "Совместная работа", "Narrative/Storytelling": "Рассказ",
}
CLASS_RU = {"turn": "реплика", "interruption": "перебивание с перехватом", "backchannel": "поддакивание",
            "failed_interruption": "перебивание без перехвата", "laughter": "смех", "silence": "неловкая пауза",
            "noise": "шум"}


def describe(values):
    v = np.asarray(values, dtype=float)
    q = np.percentile(v, [25, 50, 75, 95])
    return {"n": len(v), "min": round(float(v.min()), 3), "q25": round(float(q[0]), 3),
            "median": round(float(q[1]), 3), "mean": round(float(v.mean()), 3), "q75": round(float(q[2]), 3),
            "p95": round(float(q[3]), 3), "max": round(float(v.max()), 3)}


def track(row, speaker, annotator):
    return row[f"speaker_{speaker}_annotation_{annotator}"] or []


def tracks(rows):
    return [(r, s, a) for r in rows for s in gold.SPEAKERS for a in gold.ANNOTATORS]


# ---- разметка ----------------------------------------------------------------

def overview(rows, durations):
    actors = defaultdict(set)
    for r in rows:
        for s in gold.SPEAKERS:
            actors[r["metadata"][f"speaker_{s}_actor_id"]].add(r["conversation_id"])
    pairs = Counter(tuple(sorted(r["metadata"][f"speaker_{s}_actor_id"] for s in gold.SPEAKERS)) for r in rows)
    genders = {a: r["metadata"][f"speaker_{s}_actor_gender"] for r in rows for s in gold.SPEAKERS
               for a in [r["metadata"][f"speaker_{s}_actor_id"]]}
    minutes = [d / 60 for d in durations.values()]
    return {"conversations": len(rows), "hours": round(sum(minutes) / 60, 3), "duration_min": describe(minutes),
            "types": dict(Counter(r["metadata"]["conversation_type"] for r in rows)),
            "audio_status": dict(Counter(r["audio_status"] for r in rows)),
            "actors": len(actors), "actor_pairs": len(pairs),
            "actors_in_several_conversations": sum(len(v) > 1 for v in actors.values()),
            "max_conversations_per_pair": max(pairs.values()), "actor_genders": dict(Counter(genders.values()))}


def labels_summary(rows, durations):
    counts = {a: Counter() for a in gold.ANNOTATORS}
    lengths, empty_text = defaultdict(list), Counter()
    quality = Counter()
    for r, s, a in tracks(rows):
        events = sorted(track(r, s, a), key=lambda e: e["start_s"])
        quality["empty_tracks"] += not events
        for e in events:
            counts[a][e["label"]] += 1
            lengths[e["label"]].append(e["end_s"] - e["start_s"])
            empty_text[e["label"]] += not (e["text"] or "").strip()
            quality["non_positive_duration"] += e["end_s"] <= e["start_s"]
            quality["outside_audio"] += e["start_s"] < 0 or e["end_s"] > durations[r["conversation_id"]] + 0.05
            quality["unknown_label"] += e["label"] not in gold.FINE_TO_CLASS
        quality["overlaps_in_track"] += sum(y["start_s"] < x["end_s"] - 0.01 for x, y in zip(events, events[1:]))
    speech = {lab: n for lab, n in empty_text.items() if n and gold.FINE_TO_CLASS.get(lab) != "noise"}
    return {"events_per_annotator": {a: sum(c.values()) for a, c in counts.items()},
            "by_label": {lab: {a: counts[a][lab] for a in gold.ANNOTATORS} for lab in gold.FINE_TO_CLASS},
            "duration_s": {lab: describe(v) for lab, v in lengths.items()},
            "quality": {**{k: int(v) for k, v in quality.items()}, "speech_events_without_text": speech}}, lengths


def frame_classes(events, n):
    names = list(CLASS_RU)
    out = np.zeros(n, dtype=np.int8)
    centers = (np.arange(n) + 0.5) * FRAME_S
    for e in events:
        out[(centers >= e["start_s"]) & (centers < e["end_s"])] = 1 + names.index(gold.FINE_TO_CLASS[e["label"]])
    return out


def cohen(a, b, k):
    m = np.zeros((k, k))
    np.add.at(m, (a, b), 1)
    m /= m.sum()
    po, pe = np.trace(m), float(m.sum(1) @ m.sum(0))
    return (po - pe) / (1 - pe)


def fleiss(labels, k):
    counts = np.stack([(labels == c).sum(0) for c in range(k)], 1)
    n = labels.shape[0]
    p_i = ((counts ** 2).sum(1) - n) / (n * (n - 1))
    p_e = ((counts.sum(0) / counts.sum()) ** 2).sum()
    return float((p_i.mean() - p_e) / (1 - p_e))


def match_times(a, b, tol):
    """Соответствие моментов один к одному с допуском; возвращает разности b - a."""
    diffs, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        d = b[j] - a[i]
        if abs(d) <= tol:
            diffs.append(d)
            i, j = i + 1, j + 1
        elif d > 0:
            i += 1
        else:
            j += 1
    return diffs


def agreement(rows, durations):
    k = len(CLASS_RU) + 1
    frames = {a: [] for a in gold.ANNOTATORS}
    ends = {a: [] for a in gold.ANNOTATORS}
    for r, s, a in tracks(rows):
        frames[a].append(frame_classes(track(r, s, a), int(durations[r["conversation_id"]] / FRAME_S)))
        ends[a].append(sorted(e["end_s"] for e in track(r, s, a) if e["label"] in gold.FINE_TO_FLOOR))
    frames = {a: np.concatenate(v) for a, v in frames.items()}
    stack = np.stack([frames[a] for a in gold.ANNOTATORS])
    floor_ids = [0] + [1 + list(CLASS_RU).index(c) for c in ("turn", "interruption")]
    is_floor = np.isin(stack, floor_ids[1:]).astype(np.int8)
    tolerances = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    f1, diffs = {}, []
    for a, b in combinations(gold.ANNOTATORS, 2):
        total = sum(map(len, ends[a])) + sum(map(len, ends[b]))
        f1[f"{a}-{b}"] = [round(2 * sum(len(match_times(x, y, t)) for x, y in zip(ends[a], ends[b])) / total, 4)
                          for t in tolerances]
        diffs += [abs(d) for x, y in zip(ends[a], ends[b]) for d in match_times(x, y, 0.5)]
    # как размечает кадр второй аннотатор, если первый выбрал данный класс (среднее по всем парам)
    pairs = np.zeros((k, k))
    for a, b in combinations(gold.ANNOTATORS, 2):
        np.add.at(pairs, (frames[a], frames[b]), 1)
    pairs += pairs.T
    names = ["нет события"] + list(CLASS_RU.values())
    share = pairs / np.maximum(pairs.sum(1, keepdims=True), 1)
    return {"frame_s": FRAME_S, "classes": names, "class_confusion": np.round(share, 4).tolist(),
            "all_classes": {"cohen": {f"{a}-{b}": round(cohen(frames[a], frames[b], k), 4)
                                      for a, b in combinations(gold.ANNOTATORS, 2)},
                            "fleiss": round(fleiss(stack, k), 4)},
            "has_floor": {"fleiss": round(fleiss(is_floor, 2), 4)},
            "turn_ends_f1": {"tolerance_s": tolerances, **f1},
            "turn_ends_abs_diff_s": describe(diffs)}


# ---- эталон ------------------------------------------------------------------

def gold_summary(rows, golds, durations):
    by_type, thirds = defaultdict(Counter), Counter()
    transfer, simultaneous = [], 0
    holds = [b - a for g in golds for _, a, b in g["hold"]]
    eot_per_conv = []
    for r, g in zip(rows, golds):
        kind, dur = r["metadata"]["conversation_type"], durations[r["conversation_id"]]
        by_type[kind].update(eot=len(g["eot"]), hold=len(g["hold"]), minutes=dur / 60)
        eot_per_conv.append(len(g["eot"]))
        for s, t in g["eot"]:
            thirds[min(int(3 * t / dur), 2)] += 1
            after = [o for o in g["turns"][3 - s] if o[1] > t]
            if after:
                transfer.append(min(after)[0] - t)
        grid = np.zeros((2, int(dur / 0.01) + 2), bool)
        for s in gold.SPEAKERS:
            for a, b, _ in g["turns"][s]:
                grid[s - 1, int(a / 0.01):int(b / 0.01)] = True
        simultaneous += grid.all(0).sum() * 0.01
    total = sum(durations.values())
    return {"eot": sum(eot_per_conv), "hold": len(holds), "decision_points": sum(eot_per_conv) + len(holds),
            "eot_per_conversation": describe(eot_per_conv),
            "eot_by_third": [thirds[i] for i in range(3)],
            "by_type": {k: {"eot": v["eot"], "hold": v["hold"], "eot_per_min": round(v["eot"] / v["minutes"], 2)}
                        for k, v in by_type.items()},
            "hold_duration_s": describe(holds), "transfer_gap_s": describe(transfer),
            "transfer_overlap_share": round(float(np.mean(np.array(transfer) < 0)), 4),
            "both_hold_floor_share": round(simultaneous / total, 4)}, np.array(transfer), np.array(holds)


# ---- звук --------------------------------------------------------------------

def _points(g, s):
    return sorted([t for sp, t in g["eot"] if sp == s] + [a for sp, a, _ in g["hold"] if sp == s])


def _features(job):
    row, s, turns, points = job
    return audio.cached_features(row, s, turns, points)


def all_features(rows, golds, workers=2):
    jobs = [(r, s, g["turns"][s], _points(g, s)) for r, g in zip(rows, golds) for s in gold.SPEAKERS]
    out = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, (job, feat) in enumerate(zip(jobs, pool.map(_features, jobs)), 1):
            out[job[0]["conversation_id"], job[1]] = feat
            if i % 10 == 0:
                print(f"дорожек обработано: {i} из {len(jobs)}", flush=True)
    return out


def db_at(db, t0, t1):
    a, b = int(round(t0 / audio.HOP_S)), int(round(t1 / audio.HOP_S))
    return db[max(a, 0):b]


def audio_summary(rows, golds, feats):
    recs, vad_true, vad_pred = [], [], []
    for r in rows:
        for s in gold.SPEAKERS:
            st, db, _ = feats[r["conversation_id"], s]
            mask = audio.speech_mask(db)
            marked = np.zeros(len(db), bool)
            for e in track(r, s, "a"):
                if gold.FINE_TO_CLASS[e["label"]] != "noise":
                    marked[int(e["start_s"] / audio.HOP_S):int(e["end_s"] / audio.HOP_S)] = True
            vad_true.append(marked)
            vad_pred.append(mask)
            recs.append({"conversation": r["conversation_id"], "speaker": s, "status": r["audio_status"], **st,
                         "speech_share": float(mask.mean()), "marked_share": float(marked.mean()),
                         "noise_db": float(np.percentile(db, 10)), "speech_db": float(np.median(db[mask & marked]))})
    yt, yp = np.concatenate(vad_true), np.concatenate(vad_pred)
    pair_diff = [abs(a["duration_s"] - b["duration_s"]) for a, b in zip(recs[::2], recs[1::2])]
    num = {k: describe([x[k] for x in recs]) for k in
           ("peak", "noise_db", "speech_db", "speech_share", "marked_share", "rolloff95_hz", "share_above_8k",
            "zero_run_s", "f0_median_hz")}
    return {"tracks": len(recs), "formats": dict(Counter(f"{x['format']} {x['subtype']}, {x['sample_rate']} Гц, "
                                                         f"каналов {x['channels']}" for x in recs)),
            "max_duration_diff_s": round(max(pair_diff), 4), "tracks_with_clipping": sum(x["clipped"] > 0 for x in recs),
            "max_abs_dc": round(max(abs(x["dc"]) for x in recs), 6), **num,
            "snr_db_by_status": {k: describe([x["speech_db"] - x["noise_db"] for x in recs if x["status"] == k])
                                 for k in sorted({x["status"] for x in recs})},
            "level_vs_annotation_kappa": round(cohen(yt.astype(int), yp.astype(int), 2), 4)}, recs


def acoustics(rows, golds, feats):
    """Уровень и тон перед концом реплики и перед паузой внутри неё, относительно обычных для спикера."""
    curves = {"eot": {"db": [], "f0": []}, "hold": {"db": [], "f0": []}}
    n = int(1.0 / audio.HOP_S)
    for r, g in zip(rows, golds):
        for s in gold.SPEAKERS:
            st, db, f0 = feats[r["conversation_id"], s]
            level = float(np.median(np.concatenate([db_at(db, a, b) for a, b, _ in g["turns"][s]])))
            eots = {t for sp, t in g["eot"] if sp == s}
            for i, t in enumerate(_points(g, s)):
                kind = "eot" if t in eots else "hold"
                part = db_at(db, t - 1.0, t)
                if len(part) == n:
                    curves[kind]["db"].append(part - level)
                    curves[kind]["f0"].append(12 * np.log2(f0[i] / st["f0_median_hz"]))
    curves = {k: {m: np.stack(v) for m, v in c.items()} for k, c in curves.items()}
    out = {}
    for name, m, sel in (("level_last_300ms_db", "db", slice(-30, None)), ("pitch_last_300ms_semitones", "f0", slice(-15, None))):
        vals = {}
        for kind in curves:
            block = curves[kind][m][:, sel]
            ok = np.isfinite(block).sum(1) >= 3
            vals[kind] = np.nanmean(block[ok], axis=1)
        u = stats.mannwhitneyu(vals["eot"], vals["hold"])
        out[name] = {k: describe(v) for k, v in vals.items()}
        out[name].update(p_value=float(u.pvalue), auc=round(float(u.statistic / len(vals["eot"]) / len(vals["hold"])), 4))
    return out, curves


def inner_pauses(rows, golds, feats):
    """Паузы от 200 мс по звуку внутри общих отрезков: их разметка TurnBench отдельно не выделяет."""
    lengths = []
    for r, g in zip(rows, golds):
        for s in gold.SPEAKERS:
            mask = audio.speech_mask(feats[r["conversation_id"], s][1])
            for a, b, _ in g["turns"][s]:
                part = mask[int(a / audio.HOP_S):int(b / audio.HOP_S)]
                on = np.flatnonzero(part)
                if len(on) < 2:
                    continue
                part = part[on[0]:on[-1] + 1]
                edges = np.flatnonzero(np.diff(part.astype(np.int8)))
                lengths += list((edges[1::2] - edges[::2]) * audio.HOP_S)
    return [x for x in lengths if x >= audio.MIN_PAUSE_S - 1e-9]


def manual_summary():
    path = ROOT / "data" / "annotations" / "turns_labelstudio_labels.csv"
    final = {r["object"]: r["final_label"] for r in csv.DictReader(open(path, encoding="utf-8"))}
    tasks = json.load(open(ROOT / "data" / "manual_audio" / "tasks_turns.json", encoding="utf-8"))
    length = {p["pause_id"]: p["end"] - p["start"] for t in tasks for p in t["data"]["pauses"]}
    pauses = {k: [length[o] for o, lab in final.items() if lab == k] for k in ("eot", "hold")}
    return {"conversations": len(tasks), "minutes": round(sum(t["data"]["duration_s"] for t in tasks) / 60, 1),
            **{k: len(v) for k, v in pauses.items()}, "hold_duration_s": describe(pauses["hold"])}


# ---- графики -----------------------------------------------------------------

def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name)
    plt.close(fig)


def plot_overview(rows, durations, g_sum):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist([d / 60 for d in durations.values()], bins=12, color=BLUE, edgecolor="white")
    axes[0].set(title="Длительность разговоров", xlabel="Минуты", ylabel="Количество разговоров")
    kinds = sorted(g_sum["by_type"], key=lambda k: g_sum["by_type"][k]["eot_per_min"])
    vals = [g_sum["by_type"][k]["eot_per_min"] for k in kinds]
    n = Counter(r["metadata"]["conversation_type"] for r in rows)
    axes[1].barh([f"{TYPE_RU[k]} ({n[k]})" for k in kinds], vals, color=BLUE, height=0.6)
    for i, v in enumerate(vals):
        axes[1].text(v + 0.05, i, f"{v:.1f}".replace(".", ","), va="center", fontsize=9)
    axes[1].set(title="Концов реплик в минуту по типам разговора", xlabel="Концов реплик в минуту",
                xlim=(0, max(vals) * 1.12))
    axes[1].grid(axis="y", visible=False)
    save(fig, "eda_overview.png")


def plot_labels(l_sum, lengths):
    labels = sorted(l_sum["by_label"], key=lambda k: np.mean(list(l_sum["by_label"][k].values())))
    counts = [np.array(list(l_sum["by_label"][k].values())) for k in labels]
    means = np.array([c.mean() for c in counts])
    colors = [RED if k in gold.FINE_TO_FLOOR else BLUE for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    axes[0].barh(labels, means, color=colors, height=0.65,
                 xerr=[means - [c.min() for c in counts], [c.max() for c in counts] - means],
                 error_kw={"ecolor": "#444444", "elinewidth": 1})
    axes[0].set(title="Событий у аннотатора: среднее и разброс", xlabel="Количество событий")
    box = axes[1].boxplot([lengths[k] for k in labels], positions=range(len(labels)), orientation="horizontal", widths=0.6,
                          showfliers=False, patch_artist=True, medianprops={"color": "black"})
    for patch, c in zip(box["boxes"], colors):
        patch.set(facecolor=c, alpha=0.75)
    axes[1].set(title="Длительность событий (без выбросов)", xlabel="Секунды", xscale="log")
    axes[1].set_xticks([0.1, 0.3, 1, 3, 10, 30], ["0,1", "0,3", "1", "3", "10", "30"])
    axes[1].set_yticks(range(len(labels)), labels)
    axes[0].tick_params(labelleft=True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (RED, BLUE)]
    axes[0].legend(handles, ["спикер держит слово", "остальные события"], loc="lower right")
    save(fig, "eda_labels.png")


def plot_agreement(agr):
    share, names = np.array(agr["class_confusion"]), agr["classes"]
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    im = ax.imshow(100 * share, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
    ax.set_yticks(range(len(names)), names)
    for r, c in np.ndindex(share.shape):
        if share[r, c] >= 0.005:
            ax.text(c, r, f"{100 * share[r, c]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if share[r, c] > 0.55 else "black")
    ax.set(title="Согласие аннотаторов TurnBench по времени, %", xlabel="Метка второго аннотатора",
           ylabel="Метка первого аннотатора")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    save(fig, "eda_annotator_agreement.png")


def plot_pauses(holds, transfer, inner):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.arange(-3, 3.01, 0.1)
    axes[0].hist(np.clip(transfer, -3, 3), bins=bins, color=RED, edgecolor="white", linewidth=0.3)
    axes[0].axvline(0, color="black", linewidth=1)
    axes[0].set(title="Когда вступает собеседник относительно конца реплики",
                xlabel="Секунды (меньше нуля — ещё во время реплики; края собраны в ±3)", ylabel="Количество концов реплик")
    grid = np.arange(0.2, 3.01, 0.05)
    for vals, color, style, name in ((holds, BLUE, "-", "между отрезками (эталон)"),
                                     (np.array(inner), GRAY, "--", "внутри отрезков (по звуку, от 0,2 с)")):
        axes[1].plot(grid, [100 * np.mean(vals >= t) for t in grid], style, color=color, label=name)
    axes[1].set(title="Доля пауз внутри реплики, которые длиннее порога", xlabel="Порог тишины, секунды",
                ylabel="Доля пауз, %", ylim=(0, 105))
    axes[1].legend()
    save(fig, "eda_pauses.png")


def plot_acoustics(curves):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, m, title, ylabel in ((axes[0], "db", "Уровень голоса перед паузой", "дБ относительно медианы спикера"),
                                 (axes[1], "f0", "Высота голоса перед паузой", "Полутоны относительно медианы спикера")):
        for kind, color, name in (("eot", RED, "конец реплики"), ("hold", BLUE, "пауза внутри реплики")):
            c = curves[kind][m]
            t = np.linspace(-1, 0, c.shape[1], endpoint=False)
            lo, mid, hi = np.nanpercentile(c, [25, 50, 75], axis=0)
            ax.plot(t, mid, color=color, linewidth=2, label=name)
            ax.fill_between(t, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.set(title=title, xlabel="Секунды до конца отрезка", ylabel=ylabel)
        ax.legend(loc="lower left")
    save(fig, "eda_acoustics.png")


def plot_audio(recs):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for status, color, marker, name in (("clean", BLUE, "o", "чистая запись"), ("noisy", RED, "^", "запись с шумом")):
        sel = [r for r in recs if r["status"] == status]
        axes[0].scatter([r["noise_db"] for r in sel], [r["speech_db"] for r in sel], s=36, color=color,
                        marker=marker, edgecolor="white", linewidth=0.6, label=name)
    axes[0].set(title="Уровень шума и речи по дорожкам", xlabel="Шумовой фон, дБ", ylabel="Речь, дБ")
    axes[0].legend()
    axes[1].hist([r["rolloff95_hz"] / 1000 for r in recs], bins=20, color=BLUE, edgecolor="white")
    axes[1].set(title="Частота, ниже которой лежит 95 % энергии", xlabel="кГц", ylabel="Количество дорожек")
    save(fig, "eda_audio_quality.png")


def plot_timeline(rows, golds, feats, length=40.0):
    """По одному фрагменту из трёх разговоров разных типов: там, где больше всего смен говорящего и пауз."""
    picks, seen = [], set()
    for kind in ("Argumentative/Deliberative", "Instructional", "Narrative/Storytelling"):
        for r, g in zip(rows, golds):
            if r["metadata"]["conversation_type"] == kind and kind not in seen:
                seen.add(kind)
                picks.append((r, g))
    fig, axes = plt.subplots(len(picks), 1, figsize=(13, 2.7 * len(picks)))
    for ax, (r, g) in zip(axes, picks):
        last = feats[r["conversation_id"], 1][0]["duration_s"] - length
        pts = sorted([t for _, t in g["eot"]] + [t for _, t, _ in g["hold"]])
        start = max((p for p in pts if 1 <= p <= last), key=lambda p: sum(p <= q < p + length - 2 for q in pts)) - 1
        for s in gold.SPEAKERS:
            db = db_at(feats[r["conversation_id"], s][1], start, start + length)
            amp = 0.42 * np.clip((db + 65) / 50, 0, 1)
            base = 2 - s
            t = np.arange(len(db)) * audio.HOP_S
            ax.fill_between(t, base - amp, base + amp, color=GRAY, alpha=0.6, linewidth=0)
            for a, b, _ in g["turns"][s]:
                if b > start and a < start + length:
                    ax.axvspan(max(a - start, 0), min(b - start, length), ymin=(base + 0.5) / 2 - 0.23,
                               ymax=(base + 0.5) / 2 + 0.23, color=BLUE, alpha=0.18, linewidth=0)
            for sp, t0 in g["eot"]:
                if sp == s and start <= t0 < start + length:
                    ax.plot([t0 - start] * 2, [base - 0.45, base + 0.45], color=RED, linewidth=2)
            for sp, t0, _ in g["hold"]:
                if sp == s and start <= t0 < start + length:
                    ax.plot([t0 - start] * 2, [base - 0.45, base + 0.45], color=BLUE, linewidth=1.5, linestyle="--")
        ax.set(xlim=(0, length), ylim=(-0.5, 1.5), title=TYPE_RU[r["metadata"]["conversation_type"]])
        ax.set_yticks([1, 0], ["Спикер 1", "Спикер 2"])
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Секунды от начала фрагмента")
    handles = [plt.Rectangle((0, 0), 1, 1, color=GRAY, alpha=0.6), plt.Rectangle((0, 0), 1, 1, color=BLUE, alpha=0.18),
               plt.Line2D([], [], color=RED, linewidth=2), plt.Line2D([], [], color=BLUE, linewidth=1.5, linestyle="--")]
    fig.legend(handles, ["уровень звука", "спикер держит слово", "конец реплики", "пауза внутри реплики"],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
    save(fig, "eda_timeline.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()
    rows = audio.load_annotations()
    golds = [gold.build(r) for r in rows]
    feats = all_features(rows, golds)
    durations = {r["conversation_id"]: feats[r["conversation_id"], 1][0]["duration_s"] for r in rows}

    l_sum, lengths = labels_summary(rows, durations)
    agr = agreement(rows, durations)
    g_sum, transfer, holds = gold_summary(rows, golds, durations)
    a_sum, recs = audio_summary(rows, golds, feats)
    ac_sum, curves = acoustics(rows, golds, feats)
    inner = inner_pauses(rows, golds, feats)
    summary = {"overview": overview(rows, durations), "labels": l_sum, "agreement": agr, "gold": g_sum,
               "audio": a_sum, "acoustics_before_pause": ac_sum,
               "pauses_inside_segments_s": describe(inner),
               "hold_share_longer_than": {str(t): round(float(np.mean(holds >= t)), 4) for t in (0.2, 0.5, 0.7, 1.0, 2.0)},
               "manual": manual_summary()}
    with open(OUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    plot_overview(rows, durations, g_sum)
    plot_labels(l_sum, lengths)
    plot_agreement(agr)
    plot_pauses(holds, transfer, inner)
    plot_acoustics(curves)
    plot_audio(recs)
    plot_timeline(rows, golds, feats)
    print(f"сводка: {OUT_DIR / 'eda_summary.json'}")


if __name__ == "__main__":
    main()
