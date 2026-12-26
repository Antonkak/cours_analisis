"""Обучение: по 4 с звука до паузы и 0,2 с самой паузы модель решает, закончил ли спикер реплику."""

import json
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from numpy.lib.format import open_memmap
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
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
LONG_HOLD_S = 3.0  # такая долгая пауза «внутри реплики» сомнительна

BATCH = 64
PREDICT_BATCH = 256
LR = 1e-3
WEIGHT_DECAY = 1e-2
EVAL_EVERY = 50  # шагов; одинаково для всех вариантов, сколько бы данных в них ни было
PATIENCE = 12  # проверок без улучшения
MAX_STEPS = 6000
NOISE_SNR = (30, 20, 10, 5)

RUNS_DIR = audio.ROOT / "results" / "turns" / "training"
CLIPS_PATH = dataset.OUT_DIR / "clips.npy"


def load_points():
    """Все точки и звук перед каждой. sound_s — сколько длился последний звук перед точкой."""
    points = pd.concat([pd.read_csv(dataset.OUT_DIR / f) for f in ("points.csv", "points_synthetic.csv")],
                       ignore_index=True)
    points["pause_s"] = points.next_speech_s - points.speech_end_s
    points["y"] = (points.label == "eot").astype(int)
    points["sound_s"] = np.nan
    ready = CLIPS_PATH.exists() and CLIPS_PATH.stat().st_mtime > (dataset.OUT_DIR / "points_synthetic.csv").stat().st_mtime
    clips = np.load(CLIPS_PATH, mmap_mode="r") if ready else open_memmap(CLIPS_PATH, "w+", np.int16, (len(points), CLIP))
    for name, part in points.groupby("audio"):
        x, _ = sf.read(dataset.OUT_DIR / name, dtype="int16")
        mask = audio.speech_mask(audio.frame_db(x.astype(np.float32) / 32768, SR))
        for i, end in zip(part.index, part.speech_end_s):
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


def variant_rows(points, train, variant, seed):
    """Номера точек для обучения. train — точки TurnBench из обучающей части фолда."""
    manual = np.flatnonzero(points.source == "manual")
    synthetic = np.flatnonzero(points.source == "synthetic")
    if variant == "база":
        return train
    if variant == "база + реальные":
        return np.r_[train, manual]
    if variant == "база + часть синтетики":  # столько же и с тем же соотношением классов, сколько реальных
        rng = np.random.default_rng(seed)
        part = [rng.choice(synthetic[points.y[synthetic] == y], (points.y[manual] == y).sum(), replace=False)
                for y in (0, 1)]
        return np.r_[train, np.concatenate(part)]
    if variant == "база + синтетика":
        return np.r_[train, synthetic]
    rows = np.r_[train, manual, synthetic]
    if variant == "все данные":
        return rows
    if variant == "все данные, очистка и искажения":
        p = points.loc[rows]
        return rows[((p.sound_s >= CLICK_S) & ((p.y == 1) | (p.pause_s <= LONG_HOLD_S))).to_numpy()]
    raise ValueError(variant)


VARIANTS = ["база", "база + реальные", "база + часть синтетики", "база + синтетика", "все данные",
            "все данные, очистка и искажения"]


def split(points, fold):
    """Обучение, отложенные пары для остановки и проверка. Пары говорящих не пересекаются, seed не влияет."""
    own = np.flatnonzero(points.source == "turnbench")
    test = own[(points.fold[own] == fold).to_numpy()]
    rest = own[(points.fold[own] != fold).to_numpy()]
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=fold).split(rest, points.y[rest], points.group[rest])
    train, val = next(iter(folds))
    return rest[train], rest[val], test


def reduce_train(points, train, share, seed):
    """Случайная доля точек TurnBench с тем же соотношением классов. Меньшая доля целиком входит в большую."""
    rng = np.random.default_rng(seed)
    y = points.y.to_numpy()[train]
    return np.sort(np.concatenate([rng.permutation(train[y == c])[:round(share * (y == c).sum())] for c in (0, 1)]))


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


def distort_wave(x, generator):
    """Шум на половине примеров, от 10 до 40 дБ тише речи."""
    snr = 10 + 30 * torch.rand(len(x), 1, device=x.device, generator=generator)
    chosen = torch.rand(len(x), 1, device=x.device, generator=generator) < 0.5
    return torch.where(chosen, add_noise(x, snr, generator), x)


def distort_mel(mel, generator):
    """Темп ±10 % и вырезанные полосы спектрограммы: до 12 по частоте и до 0,3 с по времени."""
    n, bands, frames = mel.shape
    rand = lambda *size: torch.rand(*size, device=mel.device, generator=generator)
    speed = 0.9 + 0.2 * rand(n, 1)
    # правый край остаётся на месте: точка решения не сдвигается
    source = (frames - 1) - (frames - 1 - torch.arange(frames, device=mel.device)) * speed
    low = source.floor().clamp(0, frames - 1).long()
    share = (source - low).clamp(0, 1)[:, None]
    take = lambda index: mel.gather(2, index[:, None].expand(-1, bands, -1))
    mel = take(low) * (1 - share) + take((low + 1).clamp(max=frames - 1)) * share
    for size, axis, width in ((bands, 1, 12), (frames, 2, 30)):
        length = rand(n, 1) * width
        start = rand(n, 1) * (size - length)
        grid = torch.arange(size, device=mel.device)[None]
        cut = (grid >= start) & (grid < start + length)
        mel = mel.masked_fill(cut[:, :, None] if axis == 1 else cut[:, None], 0.0)
    return mel


def predict(net, mel, x, seconds=BEFORE_S, snr_db=None):
    net.eval()
    generator = torch.Generator(x.device).manual_seed(0)
    out = []
    with torch.no_grad():
        for i in range(0, len(x), PREDICT_BATCH):
            wave = x[i:i + PREDICT_BATCH].float() / 32768
            if snr_db is not None:
                wave = add_noise(wave, snr_db, generator)
            out.append(net(mel(crop(wave, seconds))).sigmoid())
    return torch.cat(out).cpu().numpy()


def crop(wave, seconds):
    return wave[:, -int((seconds + AFTER_S) * SR):]


def run(points, clips, variant, fold, seed, model, seconds=BEFORE_S, max_steps=MAX_STEPS, folder=RUNS_DIR,
        share=1.0):
    """Одно обучение. Результат пишется в файл; если он уже есть, обучение пропускается.

    share — какая доля обучающих точек TurnBench используется; отложенные пары и проверка не меняются.
    """
    suffix = "" if share == 1 else f"_tb{100 * share:g}"
    path = folder / f"{model}_{seconds:g}s_{VARIANTS.index(variant) + 1}_f{fold}_s{seed}{suffix}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    generator = torch.Generator(device).manual_seed(seed)
    train, val, test = split(points, fold)
    if share < 1:
        train = reduce_train(points, train, share, seed)
    rows = variant_rows(points, train, variant, seed)
    distort = variant == VARIANTS[-1]
    y = points.y.to_numpy()
    load = lambda index: torch.from_numpy(np.asarray(clips[np.sort(index)])).to(device)
    x_train, x_val, x_test = load(rows), load(val), load(test)
    rows, val, test = np.sort(rows), np.sort(val), np.sort(test)
    target = torch.tensor(y[rows], dtype=torch.float32, device=device)
    weight = (target == 0).sum() / target.sum()  # классы весят поровну при любом их соотношении

    net, mel = MODELS[model]().to(device), LogMel().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), MODEL_LR.get(model, LR), weight_decay=WEIGHT_DECAY)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    best, best_state, best_step, curve, losses, order = -1.0, None, 0, [], [], torch.empty(0, device=device)
    started = time.perf_counter()
    for step in range(1, max_steps + 1):
        if len(order) < BATCH:
            order = torch.cat([order, torch.randperm(len(rows), device=device, generator=generator)]).long()
        batch, order = order[:BATCH], order[BATCH:]
        net.train()
        wave = crop(x_train[batch].float() / 32768, seconds)
        features = mel(distort_wave(wave, generator) if distort else wave)
        if distort:
            features = distort_mel(features, generator)
        loss = F.binary_cross_entropy_with_logits(net(features), target[batch], pos_weight=weight)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        losses.append(loss.detach())
        if step % EVAL_EVERY == 0:
            score = average_precision_score(y[val], predict(net, mel, x_val, seconds))
            curve.append({"step": step, "loss": float(torch.stack(losses).mean()), "val_ap": float(score)})
            losses = []
            if score > best:
                best, best_step = score, step
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            elif step - best_step >= PATIENCE * EVAL_EVERY:
                break
    elapsed = time.perf_counter() - started
    net.load_state_dict(best_state)

    precision, recall, thresholds = precision_recall_curve(y[val], predict(net, mel, x_val, seconds))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    threshold = float(thresholds[np.argmax(f1[:-1])])  # порог выбираем на отложенных парах, не на проверке
    started = time.perf_counter()
    prob = predict(net, mel, x_test, seconds)
    result = {"model": model, "seconds": seconds, "variant": variant, "fold": fold, "seed": seed, "share": share,
              "train_points": len(rows), "parameters": sum(p.numel() for p in net.parameters()),
              "val_ap": float(best), "threshold": threshold, "best_step": best_step, "steps": step,
              "train_s": elapsed, "predict_ms": 1000 * (time.perf_counter() - started) / len(test),
              "memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if device == "cuda" else None, "device": device,
              "test": compute_binary_metrics(y[test], prob, threshold),
              "noise": {snr: compute_binary_metrics(y[test], predict(net, mel, x_test, seconds, snr), threshold)
                        for snr in NOISE_SNR},
              "curve": curve, "prob": dict(zip(points.point_id[test], prob.round(4).tolist()))}
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))
