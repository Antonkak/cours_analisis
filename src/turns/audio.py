"""Чтение TurnBench и признаки дорожек: уровень по кадрам, шум, спектр, основной тон.

Датасет большой, поэтому читаем по одному разговору, а посчитанное храним в data/cache/turnbench/.
"""

import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly, welch

ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = ROOT / "data" / "raw" / "turnbench" / "data"
CACHE_DIR = ROOT / "data" / "cache" / "turnbench"

HOP_S = 0.01  # шаг кадра
PITCH_SR = 16000
PITCH_WIN_S = 0.04
F0_RANGE = (60.0, 400.0)
VOICED_MIN = 0.45  # минимальный пик автокорреляции, с которого кадр считаем голосом
MIN_PAUSE_S = 0.2
SMOOTH_FRAMES = 5  # сглаживание уровня: без него громкий фон принимается за речь
SPEECH_RANGE_DB = 24  # что тише громкой речи дорожки на столько, считаем паузой (вдохи, хвосты слов)


def parquet_files():
    files = sorted(RAW_DIR.glob("dev-*.parquet"))
    if not files:
        raise SystemExit(f"нет файлов TurnBench в {RAW_DIR}: датасет скачивает notebooks/turnbench_eda.ipynb")
    return files


def load_annotations():
    """Все разговоры без аудио: идентификатор, сведения о разговоре и треки трёх аннотаторов."""
    rows = []
    for path in parquet_files():
        table = pq.ParquetFile(path)
        cols = [c for c in table.schema_arrow.names
                if "_annotation_" in c or c in ("conversation_id", "metadata", "audio_status")]
        for g in range(table.num_row_groups):
            for row in table.read_row_group(g, columns=cols).to_pylist():
                rows.append({**row, "_file": path.name, "_group": g})
    return rows


def read_track(row, speaker):
    """Дорожка спикера в исходном качестве: (отсчёты, частота, сведения о файле)."""
    col = f"speaker_{speaker}_audio"
    table = pq.ParquetFile(RAW_DIR / row["_file"]).read_row_group(row["_group"], columns=[col, "conversation_id"])
    rec = next(r for r in table.to_pylist() if r["conversation_id"] == row["conversation_id"])
    data = rec[col]["bytes"]
    info = sf.info(io.BytesIO(data))
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return x[:, 0], sr, {"sample_rate": info.samplerate, "channels": info.channels,
                         "format": info.format, "subtype": info.subtype}


def frame_db(x, sr):
    n = round(sr * HOP_S)
    if n != sr * HOP_S:
        raise ValueError(f"в {HOP_S} с не помещается целое число отсчётов при {sr} Гц: время кадров будет сбиваться")
    frames = x[: len(x) // n * n].reshape(-1, n)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def longest_run(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def pitch(y, times):
    """Основной тон в моменты times (центры окон) по автокорреляции; NaN там, где голоса нет."""
    n = int(PITCH_SR * PITCH_WIN_S)
    lo, hi = int(PITCH_SR / F0_RANGE[1]), int(PITCH_SR / F0_RANGE[0])
    out = np.full(len(times), np.nan)
    window = np.hanning(n)
    norm = np.correlate(window, window, "full")[n - 1:]
    for i, t in enumerate(times):
        a = int(t * PITCH_SR) - n // 2
        if a < 0 or a + n > len(y):
            continue
        w = (y[a:a + n] - y[a:a + n].mean()) * window
        spec = np.fft.rfft(w, 2 * n)
        ac = np.fft.irfft(np.abs(spec) ** 2)[:n]
        if ac[0] < 1e-7:
            continue
        ac = ac[:hi + 1] / ac[0] / (norm[:hi + 1] / norm[0])
        best = ac[lo:hi].max()
        if best < VOICED_MIN:
            continue
        # автокорреляция повторяется через период: берём первый пик, близкий к наибольшему
        near = [k for k in range(lo, hi) if ac[k] >= 0.9 * best and ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]]
        if near:
            out[i] = PITCH_SR / near[0]
    return out


def track_features(row, speaker, turns, points):
    """Признаки одной дорожки; points — моменты концов отрезков, вокруг которых нужен основной тон."""
    x, sr, info = read_track(row, speaker)
    db = frame_db(x, sr)
    freqs, power = welch(x, sr, nperseg=4096)
    cum = np.cumsum(power) / power.sum()
    stats = {**info, "duration_s": len(x) / sr, "peak": float(np.abs(x).max()), "dc": float(x.mean()),
             "clipped": int((np.abs(x) >= 0.999).sum()), "zero_run_s": longest_run(x == 0) / sr,
             "rolloff95_hz": float(freqs[np.searchsorted(cum, 0.95)]),
             "share_above_8k": float(power[freqs > 8000].sum() / power.sum())}
    y = resample_poly(x, PITCH_SR, sr) if sr != PITCH_SR else x
    del x
    grid = [np.arange(s + 0.05, e - 0.05, 0.1) for s, e, _ in turns]
    speaker_f0 = float(np.nanmedian(pitch(y, np.concatenate(grid)))) if grid else float("nan")
    offsets = np.arange(-1.0, 0.0, 0.02)
    f0 = np.stack([pitch(y, p + offsets) for p in points]) if len(points) else np.empty((0, len(offsets)))
    stats["f0_median_hz"] = speaker_f0
    return stats, db.astype(np.float32), f0.astype(np.float32)


def cached_features(row, speaker, turns, points):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{row['conversation_id']}_s{speaker}.npz"
    if not path.exists():
        stats, db, f0 = track_features(row, speaker, turns, points)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, stats=json.dumps(stats), db=db, f0=f0, points=np.asarray(points))
        tmp.replace(path)
    with np.load(path) as z:
        if not np.array_equal(z["points"], np.asarray(points)):
            raise SystemExit(f"кеш {path.name} посчитан для другого эталона: удалите data/cache/turnbench")
        return json.loads(str(z["stats"])), z["db"], z["f0"]


def speech_mask(db):
    """Речь по уровню сигнала: порог между шумовым фоном и громкой речью дорожки, короткие провалы закрыты."""
    db = 10 * np.log10(uniform_filter1d(10.0 ** (db.astype(np.float64) / 10), SMOOTH_FRAMES) + 1e-12)
    floor, loud = np.percentile(db, 10), np.percentile(db, 95)
    mask = db > max(floor + 0.35 * (loud - floor), loud - SPEECH_RANGE_DB)
    return close_gaps(mask, int(round(MIN_PAUSE_S / HOP_S)))


def close_gaps(mask, min_gap):
    """Закрывает паузы короче min_gap кадров."""
    out = mask.copy()
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    for end, start in zip(edges[1:-1:2], edges[2::2]):
        if start - end < min_gap:
            out[end:start] = True
    return out


def pauses(mask):
    """Все паузы дорожки: [(конец речи, начало следующей речи)] в секундах. Последняя тянется до конца записи."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    ends, starts = edges[1::2], np.r_[edges[2::2], len(mask)]
    return [(e * HOP_S, s * HOP_S) for e, s in zip(ends, starts) if s > e]
