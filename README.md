# Speech emotion recognition: tested on voices the model has never heard

![tests](https://github.com/SUBHAM09713/speech-emotion-recognition/actions/workflows/tests.yml/badge.svg)

Recognise 8 emotions (neutral, calm, happy, sad, angry, fearful, disgust, surprised) from
short speech clips. I compared three approaches, from hand-made audio features to a large
pretrained speech model, and **tested every one on actors that were left out of training**.
Many RAVDESS tutorials skip that step, and it changes the answer a lot.

**Result:** a frozen pretrained speech model (WavLM) with a simple linear classifier recognises
emotion in **unheard voices with 77% UAR**. A CNN trained from scratch gets 59%, and the classic
MFCC + SVM recipe 47% (chance is 12.5%). With the usual random split, the classic recipe *looks*
better than the CNN (71% vs 65%). Hold out the actors and the order flips.

## Data

[RAVDESS](https://zenodo.org/records/1188976) speech set (Livingstone & Russo, 2018; CC BY-NC-SA 4.0):
**1,440 clips from 24 professional actors** (12 women, 12 men). Every actor says the same two
sentences ("Kids are talking by the door", "Dogs are sitting by the door") in every emotion,
at normal and strong intensity. Neutral has only normal intensity, so it has 96 clips and the
other emotions have 192 each.

That design is the trap. In a random split, the test set holds the *same voices saying the same
words* as training, so a model can score well by recognising the actor's voice and delivery
rather than emotion. Here, every result uses **6 folds of held-out actors** (2 women + 2 men per
fold), and each clip is predicted once by a model that never heard that person. Random folds are
run as well, for comparison only.

**Metric:** unweighted average recall (UAR), the mean of per-emotion recall. This is the standard
in emotion recognition, because it doesn't reward over-predicting the commonest class. Chance is 12.5%.

## Models

Each clip is resampled to 16 kHz, silence is trimmed, and the clip is centred in a 3-second window.

| model | input | what is learned |
|---|---|---|
| **MFCC + SVM** | 40 MFCCs and their deltas, mean and spread over time (160 numbers) | RBF SVM; C picked by actor-grouped CV inside each training fold |
| **CNN** | 64-band log-mel spectrogram | 4-block CNN trained from scratch, SpecAugment masking, 40 epochs |
| **WavLM + logistic regression** | hidden states of `microsoft/wavlm-base-plus`, averaged over time | linear classifier only; WavLM itself is frozen. It was pretrained on 94k hours of unlabelled speech, never on emotion. The layer is picked by actor-grouped CV inside each training fold |

## Results

![held-out actors vs random folds](assets/actors_vs_random.png)

| model | held-out actors: UAR | ± across 6 folds | random folds: UAR | inflation |
|---|---|---|---|---|
| MFCC + SVM | 46.9% | ± 6.1 | 71.3% | **+24.4** |
| CNN on log-mel | 58.5% | ± 6.2 | 65.2% | +6.7 |
| **WavLM + logistic regression** | **77.2%** | **± 1.5** | 86.9% | +9.8 |

Accuracy and macro-F1 track UAR within about a point, so they are omitted; all three are in
`results/metrics.json`.

What this shows:

- **Random splits reward memorising voices, and they distort the comparison.** The MFCC + SVM gains
  24 points when it has heard the test actors before, because MFCC statistics capture a lot about
  *who* is speaking. The CNN gains only 7. So the random split ranks the SVM above the CNN, and
  held-out actors rank it clearly below.
- **Pretraining on plain speech transfers to emotion.** WavLM never saw an emotion label. A linear
  layer on its averaged hidden states beats both models trained on this data, and it is also the
  most stable across folds (± 1.5 points vs ± 6).
- **The middle of the network holds the emotion.** The layer search, run independently inside each
  training fold, picked **layer 6 of 12 in all 6 folds**. In speech models like this, lower layers
  tend to stay close to the raw sound and upper layers move towards the words. *How* something is
  said seems to sit in between.

![confusion matrix](assets/confusion.png)

Where WavLM still goes wrong (held-out actors):

- **Low-energy emotions blur together.** Sad is the hardest (62% recall). It is confused with calm,
  neutral and fearful. Angry (89%), surprised (85%) and disgust (85%) are the easiest.
- **Strong intensity is easier than normal**: 81% vs 74% accuracy, and the same pattern holds for all three models.
- **Women's voices scored higher than men's**: 81% vs 74% for WavLM, and the gap is similar for the
  other models. With 12 speakers of each, this may reflect these particular actors as much as
  anything general.

## Limitations

- RAVDESS is acted emotion: professional actors, two fixed sentences, studio quality, North
  American English. Real conversations are subtler and noisier, and accuracy there would be lower.
- 24 speakers is few. Each fold's test set is 4 people, so per-fold scores move by several points.
- The CNN's settings (epochs, learning rate) were fixed, not tuned per fold.
- WavLM-base-plus is used frozen. Fine-tuning it would likely do better but needs far more compute
  per fold.

## Run it

```bash
pip install -r requirements.txt
python -m src.cv       # downloads RAVDESS (208 MB); ~20 min on a laptop with a 4 GB GPU
pytest -q
```

Writes `results/metrics.json`, `results/predictions.csv` (every clip's prediction from every model)
and the charts in `assets/`.

```
src/data.py       download, file-name parsing, actor-held-out and random folds
src/features.py   loading, trimming, MFCC statistics, log-mel spectrograms
src/models.py     SVM, CNN, WavLM layer probe
src/cv.py         runs everything, writes results
src/plots.py      charts
```
