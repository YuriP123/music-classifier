"""
Listening test for MAEST layer-12 embeddings.

Picks one test track per genre in GENRES, finds its 5 nearest training tracks
by cosine similarity on standardised l12 embeddings (same setup as
compare_precision.py), prints them, and writes a notes template to
outputs/listening_test.md for recording whether the neighbours sound alike.

Usage:
    python -m scripts.listening_test [--seed 42] [--force]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize

from src.config import AUDIO_DIR, OUTPUTS_DIR, RNG
from src.data import build_dataset, load_tracks
from src.utils import get_audio_path, get_series

MAEST_DIR = OUTPUTS_DIR / "embeddings" / "maest"
NOTES_PATH = OUTPUTS_DIR / "listening_test.md"
K = 5

# Country and Blues have only 1-3 test artists, so they cover the small-genre case.
GENRES = [
    "Rock", "Electronic", "Hip-Hop", "Classical", "Jazz",
    "Folk", "International", "Pop", "Country", "Blues",
]


def load_aligned() -> tuple[pd.DataFrame, np.ndarray]:
    tracks = load_tracks()
    dataset, _ = build_dataset(tracks)
    maest_ids = np.load(MAEST_DIR / "maest_ids.npy")
    aligned = dataset.loc[get_series(dataset, "track_id").isin(maest_ids)].reset_index(drop=True)

    maest_pos = pd.Series(np.arange(len(maest_ids)), index=maest_ids)
    rows = maest_pos.loc[aligned["track_id"]].to_numpy()
    if not np.array_equal(maest_ids[rows], aligned["track_id"].to_numpy()):
        raise RuntimeError("MAEST rows are not aligned with the dataset")
    X = np.load(MAEST_DIR / "maest_l12.npy")[rows]

    meta = pd.DataFrame({
        "track_id": tracks.index.astype(int),
        "artist": tracks[("artist", "name")].astype(str).to_numpy(),
        "title": tracks[("track", "title")].astype(str).to_numpy(),
    })
    aligned = aligned[["track_id", "genre", "artist_id", "fma_split"]].merge(
        meta, on="track_id", how="left"
    )
    aligned["path"] = [get_audio_path(AUDIO_DIR, int(t)) for t in aligned["track_id"]]
    return aligned, X


def pick_queries(test: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    picks = []
    for genre in GENRES:
        pool = test[(test["genre"] == genre) & test["path"].map(lambda p: Path(p).exists())]
        if pool.empty:
            print(f"warning: no test track with audio for {genre}, skipping")
            continue
        picks.append(pool.iloc[rng.integers(len(pool))])
    return pd.DataFrame(picks)


def describe(row: pd.Series) -> str:
    return f"{row['track_id']} | {row['genre']} | {row['artist']} - {row['title']}"


def listening_test(seed: int, force: bool) -> None:
    if NOTES_PATH.exists() and not force:
        raise SystemExit(f"{NOTES_PATH} exists; pass --force to overwrite your notes")

    data, X = load_aligned()
    train_mask = (data["fma_split"] == "training").to_numpy()
    test_mask = (data["fma_split"] == "test").to_numpy()

    scaler = StandardScaler().fit(X[train_mask])
    Xtrain = np.asarray(normalize(scaler.transform(X[train_mask])))
    Xtest = np.asarray(normalize(scaler.transform(X[test_mask])))
    train = data.loc[train_mask].reset_index(drop=True)
    test = data.loc[test_mask].reset_index(drop=True)
    test["row"] = np.arange(len(test))

    queries = pick_queries(test, seed)
    lines = [
        "# Listening test: MAEST l12 nearest neighbours",
        "",
        f"seed={seed}, k={K}, cosine similarity on standardised l12 embeddings, "
        "neighbours drawn from the training split (no shared artists with test).",
        "",
        "For each query, mark each neighbour: **y** (sounds alike), **p** (partly), **n** (no).",
        "",
    ]

    rows = queries["row"].to_numpy(dtype=int)
    for qi, (_, q) in zip(rows, queries.iterrows()):
        sims = Xtrain @ Xtest[qi]
        top = np.argsort(-sims)[:K]

        print(f"\nQUERY  {describe(q)}\n       {q['path']}")
        lines += [f"## {q['genre']}: {q['artist']} - {q['title']}", "",
                  f"Query `{q['path']}` (track {q['track_id']})", "",
                  "| # | sim | genre | artist - title | path | alike? |",
                  "| - | --- | ----- | -------------- | ---- | ------ |"]
        for rank, j in enumerate(top, 1):
            n = train.iloc[j]
            same = "" if n["genre"] == q["genre"] else "  *"
            print(f"  {rank}. {sims[j]:.3f}  {describe(n)}{same}\n       {n['path']}")
            lines.append(
                f"| {rank} | {sims[j]:.3f} | {n['genre']} | {n['artist']} - {n['title']} "
                f"| `{n['path']}` |  |"
            )
        lines += ["", "Notes:", "", ""]

    NOTES_PATH.write_text("\n".join(lines))
    print(f"\n* = neighbour genre differs from query\nNotes template written to {NOTES_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=RNG)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    listening_test(args.seed, args.force)
