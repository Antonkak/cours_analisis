"""Точки для обучения из дорожек TurnBench и собранных разговоров.

Точка — пауза от 0,2 с. Время берётся из звука (конец речи спикера), из разметки — только метка:
eot — конец реплики, hold — спикер продолжит сам. Набор собирается в notebooks/turnbench_dataset.ipynb.
"""

import csv
import json

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from src.turns import audio, gold

ROOT = audio.ROOT
OUT_DIR = ROOT / "data" / "processed" / "turns"
POINT_TABLES = [OUT_DIR / "points.csv", OUT_DIR / "points_synthetic.csv"]
AUDIO_DIR = OUT_DIR / "audio"
MANUAL_DIR = ROOT / "data" / "manual_audio"
LABELS_CSV = ROOT / "data" / "annotations" / "turns_labelstudio_labels.csv"
SR = 16000
MATCH_S = 0.6  # насколько конец речи по звуку может отличаться от размеченного


def match(found, marks):
    """Каждой размеченной точке — ближайшая пауза по звуку. marks: [(время, метка)]; {номер паузы: метка}."""
    starts = np.array([a for a, _ in found])
    best = {}
    for t, label in marks:
        if not len(starts):
            break
        i = int(np.argmin(np.abs(starts - t)))
        dist = abs(starts[i] - t)
        if dist <= MATCH_S and (i not in best or dist < best[i][0]):
            best[i] = (dist, label)
    return {i: label for i, (_, label) in best.items()}


def make_points(source, conversation, speaker, group, found, labels, inner=()):
    out = []
    for i, (end, nxt) in enumerate(found[:-1]):
        label = labels.get(i) or ("hold" if i in inner else None)
        if label:
            out.append({"source": source, "conversation": conversation, "speaker": speaker, "group": group,
                        "audio": f"audio/{source}_{conversation}_s{speaker}.flac",
                        "speech_end_s": round(end, 2), "next_speech_s": round(nxt, 2), "label": label,
                        "origin": "annotators" if i in labels else "level"})
    return out


def write_audio(name, x, sr):
    y = resample_poly(x, SR, sr) if sr != SR else x
    sf.write(OUT_DIR / name, np.clip(y, -1, 1), SR, subtype="PCM_16")


def turnbench_track(job):
    row, speaker = job
    g = gold.build(row)
    x, sr, _ = audio.read_track(row, speaker)
    found = audio.pauses(audio.speech_mask(audio.frame_db(x, sr)))
    marks = [(t, "eot") for s, t in g["eot"] if s == speaker] + [(a, "hold") for s, a, _ in g["hold"] if s == speaker]
    labels = match(found, marks)
    # паузы целиком внутри общего отрезка аннотаторы не выделяют: спикер держит слово, значит hold
    inner = {i for i, (a, b) in enumerate(found) if any(s < a and b < e for s, e, _ in g["turns"][speaker])}
    group = "-".join(sorted(row["metadata"][f"speaker_{s}_actor_id"][:6] for s in gold.SPEAKERS))
    pts = make_points("turnbench", row["conversation_id"], speaker, group, found, labels, inner)
    write_audio(f"audio/turnbench_{row['conversation_id']}_s{speaker}.flac", x, sr)
    return pts, len(marks), len(labels)


def manual_track(job):
    conv, speaker, marks = job
    cid = conv["conversation_id"]
    sr, x = wavfile.read(MANUAL_DIR / "raw" / f"{conv[f'speaker_{speaker}_file']}.wav")
    x = x.astype(np.float32)
    found = audio.pauses(audio.speech_mask(audio.frame_db(x, sr)))
    labels = match(found, marks)
    pts = make_points("manual", cid, speaker, f"manual_{cid}", found, labels)
    write_audio(f"audio/manual_{cid}_s{speaker}.flac", x, sr)
    return pts, len(marks), len(labels)


def manual_jobs():
    final = {r["object"]: r["final_label"] for r in csv.DictReader(open(LABELS_CSV, encoding="utf-8"))}
    tasks = {t["data"]["conversation_id"]: t["data"]["pauses"]
             for t in json.load(open(MANUAL_DIR / "tasks_turns.json", encoding="utf-8"))}
    for conv in csv.DictReader(open(MANUAL_DIR / "conversations.csv", encoding="utf-8")):
        for s in gold.SPEAKERS:
            yield conv, s, [(p["start"], final[p["pause_id"]]) for p in tasks[conv["conversation_id"]]
                            if p["speaker"] == str(s)]



def load_points():
    points = pd.concat([pd.read_csv(f) for f in POINT_TABLES], ignore_index=True)
    points["pause_s"] = points.next_speech_s - points.speech_end_s
    points["y"] = (points.label == "eot").astype(int)
    return points


VARIANTS = ["Без добавок", "382 из разговоров", "382 из Piper", "Весь Piper", "Обе добавки",
            "Полный TurnBench и обе добавки"]


def reduce_train_n(points, train, n=3000, seed=42):
    """Одна подвыборка на фолд для опытов 1–5. Доля концов реплик остаётся прежней с точностью до одной точки."""
    if not 0 < n <= len(train):
        raise ValueError(f"Из {len(train)} точек нельзя выбрать {n} без повторений")
    rng = np.random.default_rng(seed)
    y = points.y.to_numpy()[train]
    n_eot = int(round(n * (y == 1).sum() / len(train)))
    selected = [rng.choice(train[y == c], n_eot if c == 1 else n - n_eot, replace=False) for c in (0, 1)]
    return np.sort(np.concatenate(selected))


def variant_rows(points, train, variant, seed):
    if variant != VARIANTS[-1]:
        train = reduce_train_n(points, train)
    manual = np.flatnonzero(points.source == "manual")
    synthetic = np.flatnonzero(points.source == "synthetic")
    if variant == VARIANTS[0]:
        return train
    if variant == VARIANTS[1]:
        return np.r_[train, manual]
    if variant == VARIANTS[2]:
        rng = np.random.default_rng(seed)
        y = points.y.to_numpy()
        part = [rng.choice(synthetic[y[synthetic] == c], (y[manual] == c).sum(), replace=False) for c in (0, 1)]
        return np.r_[train, np.concatenate(part)]
    if variant == VARIANTS[3]:
        return np.r_[train, synthetic]
    if variant in VARIANTS[4:]:
        return np.r_[train, manual, synthetic]
    raise ValueError(variant)


def split(points, fold):
    """Фиксированные пары для обучения, ранней остановки и проверки."""
    roles = pd.read_csv(ROOT / "results" / "turns" / "splits.csv", index_col="group")[f"fold_{fold}"]
    tb = points[points.source == "turnbench"]
    role = tb.group.map(roles)
    if role.isna().any() or not (role.eq("test") == tb.fold.eq(fold)).all():
        raise ValueError("Разбиение пар не совпадает с points.csv")
    return tuple(tb.index[role == key].to_numpy() for key in ("train", "val", "test"))
