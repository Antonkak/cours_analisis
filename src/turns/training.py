"""Обучение: по 4 с звука до паузы и 0,2 с самой паузы модель решает, закончил ли спикер реплику."""

import json
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from numpy.lib.format import open_memmap
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn
from torch.nn import functional as F
from transformers import WhisperModel
from transformers.audio_utils import mel_filter_bank

from src.common.metrics_utils import compute_binary_metrics
from src.turns import audio, dataset

SR = dataset.SR
BEFORE_S, AFTER_S = 4.0, 0.2
CLIP = int((BEFORE_S + AFTER_S) * SR)
MELS = 80
CLICK_S = 0.15  # звук короче — щелчок или вдох

BATCH = 64
PREDICT_BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-2
EVAL_EVERY = 50  # шагов; одинаково для всех вариантов, сколько бы данных в них ни было
PATIENCE = 12  # проверок без улучшения
MAX_STEPS = 6000
NOISE_SNR = (30, 20, 10, 5)

RUNS_DIR = audio.ROOT / "results" / "turns" / "training_small"
CLIPS_PATH = dataset.OUT_DIR / "clips.npy"


def load_points(*, durations=False):
    """При durations=True дополнительно считаем длину звука перед паузой для анализа данных."""
    tables = [dataset.OUT_DIR / f for f in ("points.csv", "points_synthetic.csv")]
    points = pd.concat([pd.read_csv(f) for f in tables], ignore_index=True)
    points["pause_s"] = points.next_speech_s - points.speech_end_s
    points["y"] = (points.label == "eot").astype(int)
    ready = CLIPS_PATH.exists() and CLIPS_PATH.stat().st_mtime > max(f.stat().st_mtime for f in tables)
    clips = np.load(CLIPS_PATH, mmap_mode="r") if ready else open_memmap(CLIPS_PATH, "w+", np.int16, (len(points), CLIP))
    if durations:
        points["sound_s"] = np.nan
    elif ready:
        return points, clips
    for name, part in points.groupby("audio"):
        x, _ = sf.read(dataset.OUT_DIR / name, dtype="int16")
        if durations:
            mask = audio.speech_mask(audio.frame_db(x.astype(np.float32) / 32768, SR))
        for i, end in zip(part.index, part.speech_end_s):
            if durations:
                frame = int(round(end / audio.HOP_S))
                silent = np.flatnonzero(~mask[:frame - 2])  # граница может сместиться на кадр-другой из-за передискретизации
                points.loc[i, "sound_s"] = (frame - (silent[-1] + 1 if len(silent) else 0)) * audio.HOP_S
            if not ready:
                stop = int(round((end + AFTER_S) * SR))
                clip = x[max(stop - CLIP, 0):stop]
                clips[i, CLIP - len(clip):] = clip
    if not ready:
        clips.flush()
    return points, clips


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
    roles = pd.read_csv(RUNS_DIR.parent / "splits.csv", index_col="group")[f"fold_{fold}"]
    tb = points[points.source == "turnbench"]
    role = tb.group.map(roles)
    if role.isna().any() or not (role.eq("test") == tb.fold.eq(fold)).all():
        raise ValueError("Разбиение пар не совпадает с points.csv")
    return tuple(tb.index[role == key].to_numpy() for key in ("train", "val", "test"))


class LogMel(nn.Module):
    """Спектрограмма как у Whisper: 80 полос, шаг 10 мс. Громкость записи на неё не влияет."""

    def __init__(self):
        super().__init__()
        bank = mel_filter_bank(201, MELS, 0.0, SR / 2, SR, norm="slaney", mel_scale="slaney")
        self.register_buffer("bank", torch.tensor(bank.T, dtype=torch.float32), persistent=False)
        self.register_buffer("window", torch.hann_window(400), persistent=False)

    def forward(self, x):
        spec = torch.stft(x, 400, 160, window=self.window, return_complex=True)[..., :-1].abs() ** 2
        mel = (self.bank @ spec).clamp(min=1e-10).log10()
        return (torch.maximum(mel, mel.amax((1, 2), keepdim=True) - 8) - mel.amax((1, 2), keepdim=True)) / 4 + 1


class CRNN(nn.Module):
    def __init__(self, channels=(32, 64, 128, 128), hidden=128):
        super().__init__()
        layers, last = [], 1
        for i, c in enumerate(channels):
            layers += [nn.Conv2d(last, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.MaxPool2d((2, 2 if i < 3 else 1)), nn.Dropout(0.1)]
            last = c
        self.conv = nn.Sequential(*layers)
        self.gru = nn.GRU(last * MELS // 16, hidden, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, 1))

    def forward(self, mel):
        x = self.conv(mel[:, None]).flatten(1, 2).transpose(1, 2)
        x, _ = self.gru(x)
        weight = self.attention(x).softmax(1)
        return self.head((x * weight).sum(1))[:, 0]


class Residual(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(a, b, 3, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                                  nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.skip = nn.Sequential(nn.Conv2d(a, b, 1, 2, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.relu(self.body(x) + self.skip(x))


class ResNet(nn.Module):
    def __init__(self, channels=(32, 64, 128, 256)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, channels[0], 3, 1, 1, bias=False), nn.BatchNorm2d(channels[0]), nn.ReLU())
        self.blocks = nn.Sequential(*(Residual(a, b) for a, b in zip((channels[0],) + channels, channels)))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(channels[-1], 1))

    def forward(self, mel):
        return self.head(self.blocks(self.stem(mel[:, None])).mean((2, 3)))[:, 0]


class Transformer(nn.Module):
    def __init__(self, width=192, layers=4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(MELS, width, 3, 2, 1), nn.GELU(), nn.Conv1d(width, width, 3, 2, 1), nn.GELU())
        self.position = nn.Parameter(torch.randn(1, CLIP // 640, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 4 * width, 0.1, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(width, 1))

    def forward(self, mel):
        x = self.stem(mel).transpose(1, 2)
        return self.head(self.encoder(x + self.position[:, -x.shape[1]:]).mean(1))[:, 0]


class Whisper(nn.Module):
    """Контрольная модель: энкодер Whisper tiny с готовыми весами."""

    def __init__(self):
        super().__init__()
        self.encoder = WhisperModel.from_pretrained("openai/whisper-tiny.en").encoder
        size = CLIP // 320
        self.encoder.config.max_source_positions = self.encoder.max_source_positions = size
        self.encoder.embed_positions = nn.Embedding.from_pretrained(self.encoder.embed_positions.weight[:size].clone())
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(self.encoder.config.d_model, 1))

    def forward(self, mel):
        return self.head(self.encoder(mel).last_hidden_state.mean(1))[:, 0]


MODELS = {"CRNN": CRNN, "ResNet": ResNet, "Transformer": Transformer, "Whisper tiny": Whisper}
MODEL_LR = {"Transformer": 3e-4, "Whisper tiny": 3e-5}


def add_noise(x, snr_db, generator):
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    power = x.pow(2).mean(1, keepdim=True)
    return x + noise * (power / 10 ** (snr_db / 10)).sqrt()


def predict(net, mel, x, snr_db=None):
    net.eval()
    generator = torch.Generator(x.device).manual_seed(0)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), PREDICT_BATCH):
            wave = x[i:i + PREDICT_BATCH].float() / 32768
            if snr_db is not None:
                wave = add_noise(wave, snr_db, generator)
            out.append(net(mel(wave)).sigmoid())
    return torch.cat(out).cpu().numpy()


def run(points, clips, variant, fold, seed=0, folder=RUNS_DIR, model="CRNN"):
    """Для шести основных опытов используем CRNN. Другие сети сохраняем отдельно."""
    number = VARIANTS.index(variant) + 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    generator = torch.Generator(device).manual_seed(seed)
    train, val, test = split(points, fold)
    rows = variant_rows(points, train, variant, seed)
    y = points.y.to_numpy()
    rows, val, test = np.sort(rows), np.sort(val), np.sort(test)
    x_train, x_val, x_test = (torch.from_numpy(clips[idx]).to(device) for idx in (rows, val, test))
    target = torch.tensor(y[rows], dtype=torch.float32, device=device)
    weight = (target == 0).sum() / target.sum()  # классы весят поровну при любом их соотношении

    net, mel = MODELS[model]().to(device), LogMel().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), MODEL_LR.get(model, LR), weight_decay=WEIGHT_DECAY)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_state, best_step = -1.0, None, 0
    curve, losses = [], []
    order = torch.empty(0, dtype=torch.long, device=device)
    started = time.perf_counter()
    for step in range(1, MAX_STEPS + 1):
        if len(order) < BATCH:
            order = torch.cat([order, torch.randperm(len(rows), device=device, generator=generator)])
        batch, order = order[:BATCH], order[BATCH:]
        net.train()
        features = mel(x_train[batch].float() / 32768)
        loss = F.binary_cross_entropy_with_logits(net(features), target[batch], pos_weight=weight)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach())
        if step % EVAL_EVERY == 0:
            score = average_precision_score(y[val], predict(net, mel, x_val))
            curve.append({"step": step, "loss": float(torch.stack(losses).mean()), "val_ap": float(score)})
            losses = []
            if score > best:
                best, best_step = score, step
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            elif step - best_step >= PATIENCE * EVAL_EVERY:
                break
    elapsed = time.perf_counter() - started
    net.load_state_dict(best_state)

    precision, recall, thresholds = precision_recall_curve(y[val], predict(net, mel, x_val))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    threshold = float(thresholds[np.argmax(f1[:-1])])  # порог выбираем на отложенных парах, не на проверке
    started = time.perf_counter()
    prob = predict(net, mel, x_test)
    predict_ms = 1000 * (time.perf_counter() - started) / len(test)

    def metrics(pred):
        return compute_binary_metrics(y[test], pred, threshold)

    result = {
        "variant": variant, "fold": fold, "seed": seed,
        "train_points": len(rows), "val_points": len(val), "test_points": len(test),
        "train_sources": points.source[rows].value_counts().to_dict(),
        "val_ap": float(best), "threshold": threshold, "best_step": best_step, "steps": step,
        "train_s": elapsed, "predict_ms": predict_ms, "device": device,
        "memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else None,
        "test": metrics(prob),
        "noise": {snr: metrics(predict(net, mel, x_test, snr)) for snr in NOISE_SNR},
        "curve": curve, "prob": dict(zip(points.point_id[test], prob.round(4).tolist())),
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{model.lower()}_{number}_fold{fold}_s{seed}.json"
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result
