"""Three classifiers, from hand-made features to a pretrained speech model.

1. MFCC statistics + RBF SVM. C is chosen inside each training fold by grouped (by actor) CV.
2. A small CNN on log-mel spectrograms, trained from scratch with SpecAugment-style masking.
3. WavLM-base-plus (pretrained on 94k hours of unlabelled speech, never trained on emotion):
   mean-pooled hidden states of each layer, then logistic regression. The layer (one of every
   other layer, 0-12) is chosen
   inside each training fold by grouped CV, so the test actors never influence the choice.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def fit_svm(X, y, groups):
    pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma="scale"))
    gs = GridSearchCV(pipe, {"svc__C": [1, 10, 100]}, cv=GroupKFold(4), scoring="balanced_accuracy", n_jobs=4)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, {"C": gs.best_params_["svc__C"]}


def fit_layer_probe(layers, y, groups, candidate_layers=None):
    """layers: (n_clips, n_layers, dim). Pick the layer with the best grouped-CV balanced accuracy
    on the training data, then fit on all of it."""
    n_layers = layers.shape[1]
    candidate_layers = candidate_layers or range(0, n_layers, 2)     # every other layer: 0, 2, ..., 12
    best, best_l = -1, None
    for layer in candidate_layers:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        gs = GridSearchCV(pipe, {}, cv=GroupKFold(4), scoring="balanced_accuracy", n_jobs=4)
        gs.fit(layers[:, layer], y, groups=groups)
        if gs.best_score_ > best:
            best, best_l = gs.best_score_, layer
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(layers[:, best_l], y)
    return model, best_l, round(float(best), 4)


def wavlm_layers(waves, device, sr=16000, batch_size=16):
    """Mean-pooled hidden states of every layer of microsoft/wavlm-base-plus: (n, 13, 768)."""
    import torch
    from transformers import AutoFeatureExtractor, WavLMModel
    fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(waves), batch_size):
            inp = fe(list(waves[i:i + batch_size]), sampling_rate=sr, return_tensors="pt")
            hs = model(inp.input_values.to(device), output_hidden_states=True).hidden_states
            out.append(torch.stack([h.mean(1) for h in hs], 1).float().cpu().numpy())
    return np.concatenate(out)


# ---------------------------------------------------------------- CNN on log-mel
def make_cnn(n_classes=8):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_classes))


def _mask(x, rng, max_f=10, max_t=40):
    """SpecAugment: zero one random band of frequencies and one of time per clip."""
    x = x.clone()
    for i in range(x.shape[0]):
        f, t = rng.integers(0, max_f + 1), rng.integers(0, max_t + 1)
        f0, t0 = rng.integers(0, x.shape[2] - f + 1), rng.integers(0, x.shape[3] - t + 1)
        x[i, :, f0:f0 + f] = 0
        x[i, :, :, t0:t0 + t] = 0
    return x


def train_cnn(X, y, device, epochs=40, lr=1e-3, bs=32, seed=0):
    """X: (n, 64, T) log-mel. Inputs are standardised with training-set statistics."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(), X.std()
    Xt = torch.tensor((X - mu) / sd).unsqueeze(1)
    yt = torch.tensor(y)
    model = make_cnn().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(X) + bs - 1) // bs))
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        model.train()
        for idx in torch.tensor(rng.permutation(len(X))).split(bs):
            xb = _mask(Xt[idx], rng).to(device)
            loss = loss_fn(model(xb), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model, (mu, sd)


def predict_cnn(model, norm, X, device, bs=128):
    import torch
    mu, sd = norm
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor((X[i:i + bs] - mu) / sd).unsqueeze(1).to(device)
            out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)
