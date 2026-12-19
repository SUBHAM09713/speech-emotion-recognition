"""Cross-validate the three models with held-out actors (and, for comparison, with random folds).

Usage:  python -m src.cv           (SMOKE=1: 2 folds, few epochs)
Writes results/metrics.json, results/predictions.csv and the charts in assets/.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from src import features, models
from src.data import EMOTIONS, actor_folds, index, random_folds

ROOT = Path(__file__).resolve().parent.parent
SMOKE = os.environ.get("SMOKE") == "1"


def scores(y, p):
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "uar": round(float(balanced_accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 4)}


def extract(df, dev):
    cache = ROOT / "data" / "features.npz"
    if cache.exists():
        z = np.load(cache)
        return z["mfcc"], z["mel"], z["wavlm"]
    t0 = time.time()
    waves = np.stack([features.load(p) for p in df.path])
    mfcc = np.stack([features.mfcc_stats(w) for w in waves])
    mel = np.stack([features.log_mel(w) for w in waves])
    wavlm = models.wavlm_layers(waves, dev)
    np.savez_compressed(cache, mfcc=mfcc, mel=mel, wavlm=wavlm)
    print("features", mfcc.shape, mel.shape, wavlm.shape, round(time.time() - t0), "s", flush=True)
    return mfcc, mel, wavlm


def run_folds(name, folds, df, mfcc, mel, wavlm, dev, with_cnn=True):
    y, groups = df.label.to_numpy(), df.actor.to_numpy()
    pred = {m: np.full(len(df), -1) for m in ["mfcc_svm", "cnn", "wavlm_probe"]}
    chosen = []
    for k, (tr, te) in enumerate(folds):
        t0 = time.time()
        svm, info = models.fit_svm(mfcc[tr], y[tr], groups[tr])
        pred["mfcc_svm"][te] = svm.predict(mfcc[te])
        probe, layer, inner = models.fit_layer_probe(wavlm[tr], y[tr], groups[tr])
        pred["wavlm_probe"][te] = probe.predict(wavlm[te][:, layer])
        if with_cnn:
            cnn, norm = models.train_cnn(mel[tr], y[tr], dev, epochs=3 if SMOKE else 40, seed=k)
            pred["cnn"][te] = models.predict_cnn(cnn, norm, mel[te], dev)
        chosen.append({"fold": k, "svm_C": info["C"], "wavlm_layer": int(layer), "inner_uar": inner,
                       "test_actors": sorted(map(int, set(df.actor.iloc[te]))), "sec": round(time.time() - t0)})
        print(name, chosen[-1], {m: scores(y[te], p[te])["uar"] for m, p in pred.items() if (p[te] >= 0).all()},
              flush=True)
    done = {m: p for m, p in pred.items() if (p >= 0).all()}
    per_fold = {m: [scores(y[te], p[te])["uar"] for _, te in folds] for m, p in done.items()}
    return {"overall": {m: scores(y, p) for m, p in done.items()},
            "fold_uar_mean_sd": {m: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)] for m, v in per_fold.items()},
            "folds": chosen}, done


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    df = index()
    mfcc, mel, wavlm = extract(df, dev)
    k = 2 if SMOKE else 6
    res = {"clips": len(df), "actors": int(df.actor.nunique()),
           "clips_per_emotion": df.emotion.value_counts().to_dict(),
           "majority_class_accuracy": round(float(df.label.value_counts(normalize=True).max()), 4)}
    res["held_out_actors"], pred = run_folds("actors", actor_folds(df, k), df, mfcc, mel, wavlm, dev)
    res["random_folds"], _ = run_folds("random", random_folds(df, k), df, mfcc, mel, wavlm, dev)

    y = df.label.to_numpy()
    best = max(pred, key=lambda m: res["held_out_actors"]["overall"][m]["uar"])
    res["best_model"] = best
    res["confusion_best"] = confusion_matrix(y, pred[best], labels=range(8)).tolist()
    res["per_emotion_recall_best"] = {e: round(float((pred[best][y == i] == i).mean()), 4) for i, e in enumerate(EMOTIONS)}
    for col in ["intensity", "sex"]:
        res[f"accuracy_by_{col}"] = {m: {v: round(float((p[df[col] == v] == y[df[col] == v]).mean()), 4)
                                         for v in sorted(df[col].unique())} for m, p in pred.items()}

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    suffix = "_smoke" if SMOKE else ""
    (out / f"metrics{suffix}.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame({"file": df.path.map(lambda p: Path(p).name), "actor": df.actor, "emotion": df.emotion,
                  **{f"pred_{m}": [EMOTIONS[i] for i in p] for m, p in pred.items()}}).to_csv(out / f"predictions{suffix}.csv", index=False)
    if not SMOKE:
        from src.plots import confusion, held_out_vs_random
        held_out_vs_random(res, ROOT / "assets" / "actors_vs_random.png")
        confusion(res, ROOT / "assets" / "confusion.png")
    print(json.dumps({k: res[k] for k in ["held_out_actors", "random_folds"]}, indent=1)[:3000])
    print("SER_DONE", flush=True)


if __name__ == "__main__":
    main()
