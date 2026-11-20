from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from src import utils
from src.utils import get_series
from src.config import DATASET_CSV, IDS_PATH, METADATA_DIR, X_PATH
from src.features import feature_column_names, run_extraction

@dataclass
class Splits:
    X: np.ndarray
    y: np.ndarray
    y_enc: np.ndarray
    label_encoder: LabelEncoder
    scaler: StandardScaler
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    dev_mask: np.ndarray
    groups: np.ndarray
    Xtrain: np.ndarray
    Xval: np.ndarray
    Xtest: np.ndarray
    Ytrain: np.ndarray
    Yval: np.ndarray
    Ytest: np.ndarray

def load_tracks() -> pd.DataFrame:
    tracks = utils.load(METADATA_DIR / "tracks.csv")
    if not isinstance(tracks, pd.DataFrame):
        raise TypeError("Unable to load tracks")
    else:
        return tracks

def build_genre_labels(tracks: pd.DataFrame) -> pd.DataFrame:
    subsets = tracks[("set", "subset")]
    genres = tracks[("track", "genre_top")]

    if not isinstance(subsets, pd.Series):
        raise TypeError("series `subsets` does not exist")

    if not isinstance(genres, pd.Series):
        raise TypeError("series `genres` does not exist")

    mask = (subsets <= "medium") & (genres).notna()
    labels = genres.loc[mask].astype(str).to_frame(name="genre")
    labels.index.name = "track_id"
    return labels

def mapEdmLabels(genre_ids,edm_hash: dict[int,str]) -> list[str]:
    if not isinstance(genre_ids, (list, tuple,set)):
        return []
    labels = {
            edm_hash[genre_id]
            for genre_id in genre_ids
            if genre_id in edm_hash
    }
    return sorted(labels)



def build_edmLookup() -> dict[int,str]:
    genres = pd.read_csv(METADATA_DIR / "genres.csv").set_index("genre_id")
    mask = (
        (genres["top_level"] == 15) & (genres.index != 15)
    )
    edm_genres = genres.loc[mask]

    return edm_genres["title"].to_dict()

def load_or_extract_features(track_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X: np.ndarray
    ids: np.ndarray
    if X_PATH.exists() and IDS_PATH.exists():
        X, ids = np.load(X_PATH), np.load(IDS_PATH)
    else:
        X, ids = run_extraction(track_ids)

    if X.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix, got shape {X.shape}")
    if ids.ndim != 1 or len(ids) != len(X):
        raise ValueError(
            f"Track IDs {ids.shape} do not match feature rows {X.shape}"
        )
    return X, ids

def make_splits(dataset: pd.DataFrame, feature_cols: list[str], subgenre=False) -> Splits:
    X = dataset[feature_cols].to_numpy()
    if subgenre:
        y = dataset["subgenre"].to_numpy()
    else:
        y = dataset["genre"].to_numpy()

    label_encoder = LabelEncoder().fit(y)
    y_enc = label_encoder.transform(y)

    train_mask = (dataset["fma_split"] == "training").to_numpy()
    val_mask = (dataset["fma_split"] == "validation").to_numpy()
    test_mask = (dataset["fma_split"] == "test").to_numpy()

    train_artists = set(dataset.loc[train_mask, "artist_id"])
    test_artists = set(dataset.loc[test_mask, "artist_id"])
    assert not (train_artists & test_artists)

    scaler = StandardScaler().fit(X[train_mask])
    return Splits(
        X=X,
        y=y,
        y_enc=y_enc,
        label_encoder=label_encoder,
        scaler=scaler,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        dev_mask=~test_mask,
        groups=dataset["artist_id"].to_numpy(),

        Xtrain=np.asarray(scaler.transform(X[train_mask]), dtype=np.float64),
        Xval= np.asarray(scaler.transform(X[val_mask]), dtype=np.float64),
        Xtest=np.asarray(scaler.transform(X[test_mask]), dtype=np.float64),

        Ytrain=y_enc[train_mask],
        Yval=y_enc[val_mask],
        Ytest=y_enc[test_mask],
    )


def overlap_report(dataset: pd.DataFrame, split_col: str = "fma_split") -> None:
    train_artists = set(dataset.loc[dataset[split_col] == "training", "artist_id"])
    val_artists = set(dataset.loc[dataset[split_col] == "validation", "artist_id"])
    test_artists = set(dataset.loc[dataset[split_col] == "test", "artist_id"])

    pairs = {
        "train ∩ val": train_artists & val_artists,
        "train ∩ test": train_artists & test_artists,
        "val ∩ test": val_artists & test_artists,
    }
    for name, shared in pairs.items():
        print(f"{name}: {len(shared)} artists")

    test_df = dataset[dataset[split_col] == "test"]
    artists = test_df["artist_id"]
    if not isinstance(artists, pd.Series):
        raise TypeError("unable to find series: artists")
    leaked = artists.isin(list(train_artists)).sum()
    print(
        f"test tracks with artist also in train: {leaked} / {len(test_df)} "
        f"({leaked / len(test_df):.1%})"
    )

def pick_subgenre(genre_ids: list[int], allowed: set, genre: pd.DataFrame):
    matches = set(genre_ids) & allowed
    if len(matches) != 1:
        return None
    kept = [gid for gid in genre_ids if gid in allowed]
    if len(kept) == 0:
        return None
    return genre.loc[kept[0], "title"]

def build_subgenres(
    tracks: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if tracks is None:
        tracks = load_tracks()
    genre = pd.read_csv(METADATA_DIR / "genres.csv").set_index("genre_id")

    subsets = get_series(tracks, ("set", "subset"))
    top_genres = get_series(tracks, ("track", "genre_top"))

    mask = (subsets <= "medium") & top_genres.notna()
    subset_df = tracks.loc[mask].copy()

    subset_genres = get_series(subset_df, ("track", "genre_top"))
    rock_df = subset_df.loc[subset_genres == "Rock"].copy()
    edm_df = subset_df.loc[subset_genres == "Electronic"].copy()

    rock_split = get_series(rock_df, ("set", "split"))
    edm_split = get_series(edm_df, ("set", "split"))

    rock_train = rock_df.loc[rock_split == "training"]
    edm_train = edm_df.loc[edm_split == "training"]

    rock_ids = get_series(rock_train, ("track", "genres")).dropna().explode()
    rock_ids = rock_ids.loc[rock_ids != 12]

    edm_ids = get_series(edm_train, ("track", "genres")).dropna().explode()
    edm_ids = edm_ids.loc[edm_ids != 15]
    rock_counts = rock_ids.value_counts()
    edm_counts = edm_ids.value_counts()
    filtered_rock = rock_counts[rock_counts >= 200]
    filtered_edm = edm_counts[edm_counts >= 200]
    rock_branch = set(
        genre.index[
            (genre["top_level"] == 12) & (genre.index != 12)
        ]
    )
    electronic_branch = set(
        genre.index[
            (genre["top_level"] == 15) & (genre.index != 15)
        ]
    )
    allowed_rock = set(filtered_rock.index) & rock_branch
    allowed_edm = set(filtered_edm.index) & electronic_branch
    rock_df = rock_df.copy()
    edm_df = edm_df.copy()
    rock_df["subgenre"] = rock_df[("track","genres")].map(
            lambda ids: pick_subgenre(ids, allowed_rock,genre )
    )
    edm_df["subgenre"] = edm_df[("track","genres")].map(
            lambda ids: pick_subgenre(ids, allowed_edm,genre )
    )
    
    print(rock_df["subgenre"].isna().mean())
    print(rock_df.loc[rock_df[("set","split")] == "training" , "subgenre"].value_counts())

    print(edm_df["subgenre"].isna().mean())
    print(edm_df.loc[edm_df[("set","split")] == "training" , "subgenre"].value_counts())

    return rock_df, edm_df

def build_dataset(tracks: pd.DataFrame | None = None, subgenre=False):
    if tracks is None:
        tracks = load_tracks()

    genre_labels = build_genre_labels(tracks)
    subset_ids = np.asarray(genre_labels.index, dtype=np.int32)
    X_raw, track_ids = load_or_extract_features(subset_ids)

    feature_cols = feature_column_names()
    assert len(feature_cols) == X_raw.shape[1], (len(feature_cols), X_raw.shape[1])

    features_df = pd.DataFrame(X_raw, columns=feature_cols)
    features_df["track_id"] = track_ids

    dataset = features_df.merge(genre_labels.reset_index(), on="track_id", how="inner")

    artist_split = pd.DataFrame({
        "track_id": tracks.index.astype(int),
        "artist_id": tracks[("artist", "id")].to_numpy(),
        "fma_split": tracks[("set", "split")].astype(str).to_numpy(),
    })

    dataset = dataset.merge(artist_split, on="track_id", how="left")
    if subgenre == True:
        print("----------SUBGENRE TARGETED------------")
        subRockdf, subEdmdf= build_subgenres(tracks)
        rock_labels = (
            subRockdf["subgenre"]
            .rename_axis("track_id")
            .reset_index()
            .dropna(subset="subgenre")
        )
        edm_labels = (
                subEdmdf["subgenre"]
                .rename_axis("track_id")
                .reset_index()
                .dropna(subset="subgenre")
        )
        labels = pd.concat([rock_labels,edm_labels], ignore_index=True)
        subgenreDataset = dataset.merge(labels,on="track_id", how="left")
        return subgenreDataset, feature_cols

    dataset.to_csv(DATASET_CSV, index=False)
    return dataset, feature_cols
