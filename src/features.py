"""Audio -> features. Every clip is resampled to 16 kHz mono, leading/trailing silence is trimmed,
and the result is centre-cropped or zero-padded to 3 seconds."""

import numpy as np

SR = 16000
SECONDS = 3.0


def load(path, sr=SR, seconds=SECONDS):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=30)
    return fix_length(y, int(sr * seconds))


def fix_length(y, n):
    if len(y) >= n:
        start = (len(y) - n) // 2
        return y[start:start + n]
    pad = n - len(y)
    return np.pad(y, (pad // 2, pad - pad // 2))


def mfcc_stats(y, sr=SR, n_mfcc=40):
    """Mean and standard deviation over time of 40 MFCCs and their deltas: 160 numbers per clip."""
    import librosa
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    d = librosa.feature.delta(m)
    return np.concatenate([m.mean(1), m.std(1), d.mean(1), d.std(1)]).astype(np.float32)


def log_mel(y, sr=SR, n_mels=64):
    """64-band log-mel spectrogram, 25 ms windows every 10 ms: shape (64, 301) for 3 s."""
    import librosa
    s = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=n_mels)
    return librosa.power_to_db(s, ref=1.0, top_db=80).astype(np.float32)
