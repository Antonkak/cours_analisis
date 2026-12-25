"""Синтетические разговоры: тексты из data/synthetic/dialogs/ озвучивает Piper, каждый спикер — на своей дорожке.

В тексте строка — реплика, спикеры чередуются, «/» — место, где говорящий делает паузу. Границы реплик известны
заранее, а точки ищутся по звуку так же, как в TurnBench. Набор собирается в notebooks/turnbench_synthetic.ipynb.
"""

import numpy as np
from piper import PiperVoice, SynthesisConfig
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import resample_poly

from src.turns import audio, dataset, gold

DIALOGS_DIR = audio.ROOT / "data" / "synthetic" / "dialogs"
PIPER_DIR = audio.ROOT / "data" / "raw" / "piper"
VOICE_FILE = "en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx"  # путь в rhasspy/piper-voices
VOICES = 904
TRIM_DB = 40  # тишину по краям куска, которую добавляет синтезатор, срезаем: длину паузы задаём сами
FADE_S = 0.1  # на столько речь стихает раньше, чем кончается кусок: вычитаем из вставляемой тишины
RESPONSE_S = (-0.2, 0.6)  # через сколько после реплики отвечает собеседник; меньше нуля — чуть раньше её конца

voice = None


def load_dialogs():
    """[{dialog, topic, turns: [текст реплики с «/»]}] из всех файлов по порядку."""
    out = []
    for path in sorted(DIALOGS_DIR.glob("*.txt")):
        for block in path.read_text(encoding="utf-8").split("# ")[1:]:
            topic, *turns = [line.strip() for line in block.splitlines() if line.strip()]
            out.append({"dialog": f"d{len(out) + 1:03d}", "file": path.stem, "topic": topic, "turns": turns})
    return out


def clean(text):
    """Текст реплики без отметок пауз."""
    return " ".join(text.replace("/", " ").split())


def trim(x, sr):
    db = audio.frame_db(x, sr)
    loud = np.flatnonzero(db > db.max() - TRIM_DB)
    n = int(sr * audio.HOP_S)
    return x[loud[0] * n:(loud[-1] + 1) * n]


def say(text, config, rng):
    """Одна реплика: куски между «/» озвучиваются отдельно; без знака в конце ставим запятую, чтобы тон не падал.

    Доля озвученных отметок у каждой реплики своя: живой человек то говорит гладко, то запинается на каждом слове.
    """
    keep = rng.random()
    parts = []
    for piece in text.split("/"):
        if parts and rng.random() > keep:
            parts[-1] += " " + piece.strip()
        else:
            parts.append(piece.strip())
    parts = [p if p[-1] in ".,?!" else p + "," for p in parts]
    out = []
    for part in parts:
        x = np.concatenate([c.audio_float_array for c in voice.synthesize(part, config)])
        out.append(trim(resample_poly(x, dataset.SR, voice.config.sample_rate).astype(np.float32), dataset.SR))
    return out


def noise(n, rng):
    """Комнатный шум: мощность падает с частотой."""
    size = next_fast_len(n, real=True)  # при произвольной длине преобразование Фурье занимает сотни мегабайт
    spectrum = rfft(rng.standard_normal(size, dtype=np.float32))
    x = irfft(spectrum / np.sqrt(np.arange(len(spectrum), dtype=np.float32) + 1), size)[:n]
    return x / x.std()


def make_conversation(job):
    """Озвучивает один разговор. pauses — длины пауз, floors — уровни фона (дБ относительно громкой речи)."""
    global voice
    dialog, take, speakers, pauses, floors, seed = job
    voice = voice or PiperVoice.load(PIPER_DIR / VOICE_FILE)
    sr = dataset.SR
    rng = np.random.default_rng(seed)
    configs = [SynthesisConfig(speaker_id=int(s), length_scale=rng.uniform(0.85, 1.15)) for s in speakers]
    now, placed = 1.0, []
    for i, text in enumerate(dialog["turns"]):
        t = max(now, 0.0)
        start, pieces = t, say(text, configs[i % 2], rng)
        for k, piece in enumerate(pieces):
            placed.append((i % 2, t, piece))
            t += len(piece) / sr
            if k < len(pieces) - 1:
                t += max(rng.choice(pauses) - FADE_S, 0.17)
        placed[-1] += ((start, t),)  # границы реплики храним вместе с её последним куском
        now = t + rng.uniform(*RESPONSE_S)
    n = int((now + 2) * sr)
    cid, points, seconds = f"{dialog['dialog']}{take}", [], 0.0
    for s in (0, 1):
        x, turns = np.zeros(n), []
        for item in placed:
            if item[0] == s:
                a = int(item[1] * sr)
                x[a:a + len(item[2])] += item[2]
                seconds += len(item[2]) / sr
                turns += item[3:]
        loud = np.percentile(audio.frame_db(x[x != 0], sr), 95)
        x += noise(n, rng) * 10 ** ((loud + rng.choice(floors)) / 20)
        x = x.astype(np.float32)
        found = audio.pauses(audio.speech_mask(audio.frame_db(x, sr)))
        labels = dataset.match(found, [(e, "eot") for _, e in turns])
        inner = {i for i, (a, b) in enumerate(found) if any(p < a and b < e for p, e in turns)}
        speaker = gold.SPEAKERS[s]
        points += dataset.make_points("synthetic", cid, speaker, f"synthetic_{dialog['dialog']}", found, labels, inner)
        dataset.write_audio(f"audio/synthetic_{cid}_s{speaker}.flac", x, sr)
    return points, seconds
