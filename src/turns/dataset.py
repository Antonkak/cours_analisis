"""Точки для обучения из дорожек TurnBench и собранных разговоров.

Точка — пауза от 0,2 с. Время берётся из звука (конец речи спикера), из разметки — только метка:
eot — конец реплики, hold — спикер продолжит сам. Набор собирается в notebooks/turnbench_dataset.ipynb.
"""

import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from src.turns import audio, gold

ROOT = audio.ROOT
OUT_DIR = ROOT / "data" / "processed" / "turns"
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
