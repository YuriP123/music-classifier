# FMA Music Genre Classifier

Classical-feature genre classification on the [Free Music Archive (FMA) medium](https://github.com/mdeff/fma) subset: ~25k thirty-second clips, 16 top-level genres.

Paper: [FMA: A Dataset For Music Analysis](https://arxiv.org/abs/1612.01840).

## Data leakage

FMA tracks from the same artist share similar auditory features. A random split puts some of those tracks in train and some in test. Nearest-neighbor and tree models then partly re-identify the artist instead of learning genre.

The official FMA `training` / `validation` / `test` split keeps artists entirely on one side. Grouped 5-fold CV uses `StratifiedGroupKFold` on `artist_id` and never touches the official test set.

| Model               | Random-split test (leaked) | After leakage fix | Grouped 5-fold CV |
| ------------------- | -------------------------- | ----------------- | ----------------- |
| LightGBM            | —                          | **0.591**         | 0.606             |
| XGBoost             | —                          | 0.578             | **0.610**         |
| MLP                 | 0.634                      | 0.577             | 0.599             |
| Random Forest       | 0.613                      | 0.550             | 0.556             |
| k-NN (84 features)  | 0.577                      | 0.504             | 0.529             |
| k-NN (top-10 ANOVA) | 0.511                      | 0.456             | 0.480             |
| Logistic Regression | 0.452                      | 0.427             | 0.449             |

XGBoost and LightGBM were added after the split was fixed, so they have no leaked-holdout number. k-NN dropped the most (−7.3 points), which is what you would expect if the old test set contained neighbors from the same artist.

Accuracy is dominated by Rock and Electronic. Macro-F1 on the official test set is much lower (~0.33–0.37 for the tree/MLP models), which is the number that actually reflects rare classes (Blues, Easy Listening, Pop).

## MAEST Findings

| Genre               | 84 features | MAEST l7 | MAEST l12 |
| ------------------- | ----------- | -------- | --------- |
| Blues               | 0.000       | 0.012    | 0.050     |
| Easy Listening      | 0.000       | 0.000    | 0.000     |
| Country             | 0.006       | 0.650    | 0.622     |
| Soul-RnB            | 0.012       | 0.012    | 0.026     |
| Pop                 | 0.061       | 0.097    | 0.183     |
| Instrumental        | 0.157       | 0.187    | 0.175     |
| Jazz                | 0.179       | 0.451    | 0.654     |
| International       | 0.182       | 0.505    | 0.657     |
| Experimental        | 0.188       | 0.340    | 0.348     |
| Folk                | 0.236       | 0.376    | 0.436     |
| Spoken              | 0.333       | 0.233    | 0.283     |
| Classical           | 0.492       | 0.879    | 0.918     |
| Hip-Hop             | 0.524       | 0.808    | 0.826     |
| Electronic          | 0.525       | 0.741    | 0.780     |
| Rock                | 0.664       | 0.794    | 0.831     |
| Old-Time / Historic | 0.953       | 1.000    | 0.996     |
| macro               | 0.282       | 0.443    | 0.487     |
| micro               | 0.444       | 0.613    | 0.652     |

- Blues, Easy Listening, Soul-RnB, Country and Spoken have only 1–3 test artists each, so their scores are noisy.

### Listening test (MAEST l12)

One test track per genre, 5 nearest training tracks by cosine similarity on standardised l12 embeddings (`python -m scripts.listening_test`, seed 42). Each neighbour rated y (sounds alike), p (partly) or n (no). Overall: 28 y, 8 p, 14 n out of 50.

| Query genre   | y / p / n | Notes |
| ------------- | --------- | ----- |
| Rock          | 5 / 0 / 0 | |
| Hip-Hop       | 5 / 0 / 0 | All clearly hip-hop |
| Jazz          | 5 / 0 / 0 | Two neighbours labelled Experimental still sound alike |
| Folk          | 5 / 0 / 0 | |
| Electronic    | 3 / 2 / 0 | Query and neighbours are all chiptune; little variety |
| International | 2 / 3 / 0 | All reggae/dub or dub-influenced |
| Country       | 2 / 3 / 0 | No Country-labelled neighbours, but all pass as country or folk |
| Classical     | 0 / 0 / 5 | Medieval choral query (MAEST: Classical---Medieval 0.98); all 5 neighbours are one artist, and MAEST gives the top neighbour no confident style (highest score 0.12) |
| Pop           | 0 / 0 / 5 | Neighbours are instrumental IDM-style electronic. The query itself is electronic, not pop, so the neighbours match its sound; the ratings were made against the Pop label |
| Blues         | 1 / 0 / 4 | Low similarity (≤0.33); 4 of 5 neighbours are one rock artist |

- Blues and Classical failed. In both, neighbours came mostly from one artist; the Blues neighbours also had low similarity (≤0.33), so the training set has nothing close to that query. The Pop query is mislabelled electronic in FMA, and its neighbours match how it sounds. Jazz and Country also sound better than their label scores suggest. FMA genre tags are coarse and sometimes wrong, so precision@10 understates l12.
- Neighbours clump by artist (one artist filled 5/5 Classical slots and 4/5 Blues slots). A recommender built on this should cap neighbours per artist.
- One query per genre is a small sample; Blues and Pop (with a query that actually sounds like pop) should be rechecked with other seeds.

## Setup

1. Download [fma_metadata.zip](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip) and [fma_medium.zip](https://os.unil.cloud.switch.ch/fma/fma_medium.zip) from the [FMA repo](https://github.com/mdeff/fma).

```
data/
  fma_metadata/tracks.csv
  fma_medium/000/000002.mp3
  ...
```

1. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

From the repo root:

```bash
python3 -m src.basepipeline

```

## Repo layout

| Path                  | Role                                                                               |
| --------------------- | ---------------------------------------------------------------------------------- |
| `src/config.py`       | Paths, sample rate, model constants                                                |
| `src/features.py`     | Parallel librosa extraction (84-d vectors)                                         |
| `src/data.py`         | Where you put FMA files, metadata, etc.                                            |
| `src/train.py`        | Model defs, fit, pickle artifacts (`model`, `scaler`, `label_encoder`, `features`) |
| `src/evaluate.py`     | Test reports, confusion matrix, grouped CV                                         |
| `src/basepipeline.py` | End-to-end entry point                                                             |
| `src/utils.py`        | FMA metadata loader and mp3 path helper                                            |
