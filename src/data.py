"""RAVDESS speech: 24 professional actors (12 female, 12 male), 1,440 clips.

Each clip is one actor saying one of two fixed sentences with one of 8 emotions, at normal or
strong intensity (neutral has normal only, so it has half as many clips).

Filename = modality-channel-emotion-intensity-statement-repetition-actor.wav,
e.g. 03-01-05-02-01-01-12.wav = angry, strong, statement 1, actor 12 (even = female).

Because every actor says the same two sentences in every emotion, a random split puts the same
voice in training and test. All headline results here use folds of held-out actors.
Source: Livingstone & Russo (2018), https://zenodo.org/records/1188976 (CC BY-NC-SA 4.0).
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
ROOT = Path(__file__).resolve().parent.parent / "data"
EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def parse_name(name: str) -> dict:
    parts = Path(name).stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"unexpected RAVDESS file name: {name}")
    mod, ch, emo, inten, stmt, rep, actor = map(int, parts)
    return {"emotion": EMOTIONS[emo - 1], "label": emo - 1, "intensity": "strong" if inten == 2 else "normal",
            "statement": stmt, "repetition": rep, "actor": actor, "sex": "female" if actor % 2 == 0 else "male"}


def download():
    zpath = ROOT / "ravdess_speech.zip"
    out = ROOT / "ravdess"
    if not out.exists():
        if not zpath.exists():
            import urllib.request
            ROOT.mkdir(exist_ok=True)
            urllib.request.urlretrieve(URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
    return out


def index() -> pd.DataFrame:
    files = sorted(download().rglob("*.wav"))
    df = pd.DataFrame([{"path": str(f), **parse_name(f.name)} for f in files])
    assert len(df) == 1440 and df.actor.nunique() == 24, (len(df), df.actor.nunique())
    return df


def actor_folds(df: pd.DataFrame, k: int = 6, seed: int = 0):
    """k folds of held-out actors, each with equal numbers of women and men (2 + 2 for k = 6)."""
    rng = np.random.default_rng(seed)
    f = rng.permutation(sorted(df.loc[df.sex == "female", "actor"].unique()))
    m = rng.permutation(sorted(df.loc[df.sex == "male", "actor"].unique()))
    groups = [set(a) | set(b) for a, b in zip(np.array_split(f, k), np.array_split(m, k))]
    return [(np.flatnonzero(~df.actor.isin(g)), np.flatnonzero(df.actor.isin(g))) for g in groups]


def random_folds(df: pd.DataFrame, k: int = 6, seed: int = 0):
    """Stratified random folds, the common tutorial setup: every actor is in train and test."""
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(df)), df.label))
