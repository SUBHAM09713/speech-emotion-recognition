import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import EMOTIONS

NAMES = {"mfcc_svm": "MFCC stats + SVM", "cnn": "CNN on log-mel (from scratch)",
         "wavlm_probe": "WavLM embeddings + logistic reg."}


def held_out_vs_random(res, path):
    path.parent.mkdir(exist_ok=True)
    ms = [m for m in NAMES if m in res["held_out_actors"]["overall"]]
    a = [res["held_out_actors"]["overall"][m]["uar"] * 100 for m in ms]
    r = [res["random_folds"]["overall"][m]["uar"] * 100 for m in ms]
    x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=120)
    b1 = ax.bar(x - 0.2, r, 0.4, color="#cccccc", label="random folds (same actors in train and test)")
    b2 = ax.bar(x + 0.2, a, 0.4, color="#2a6fb0", label="held-out actors (voices never heard)")
    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(12.5, color="#999", ls=":", lw=1)
    ax.text(len(ms) - 0.5, 13.5, "chance (8 emotions)", fontsize=7, color="#777", ha="right")
    ax.set_xticks(x)
    ax.set_xticklabels([NAMES[m] for m in ms], fontsize=8)
    ax.set_ylabel("unweighted average recall (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def confusion(res, path):
    cm = np.array(res["confusion_best"], dtype=float)
    cm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=120)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(j, i, f"{cm[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xticks(range(8))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(8))
    ax.set_yticklabels(EMOTIONS, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{NAMES[res['best_model']]}, held-out actors (% of each true emotion)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
