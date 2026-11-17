# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%
import pandas as pd
from src.data import load_tracks
from src.config import METADATA_DIR
from src.utils import get_series


tracks = load_tracks()
genre = pd.read_csv(METADATA_DIR/"genres.csv").set_index("genre_id")
rock = genre.loc[ (genre["parent"] != 0) & (genre["top_level"] == 12)]
electronic = genre.loc[ (genre["parent"] != 0) & (genre["top_level"] == 15)]

def pick_subgenre(genre_ids, allowed):
    kept = [gid for gid in genre_ids if gid in allowed]
    if len(kept) == 0:
        return None
    return genre.loc[kept[0], "title"]

def build_subgenres(tracks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    subsets = get_series(tracks, ("set", "subset"))
    top_genres = get_series(tracks, ("track", "genre_top"))
    subset_df = tracks.loc[(subsets <= "medium") & top_genres.notna()]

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
    allowed_rock = set(filtered_rock.index)
    allowed_edm = set(filtered_edm.index)

    rock_labels = get_series(rock_df, ("track", "genres")).map(
        lambda ids: pick_subgenre(ids, allowed_rock)
    )
    edm_labels = get_series(edm_df, ("track", "genres")).map(
        lambda ids: pick_subgenre(ids, allowed_edm)
    )
    rock_df["subgenre"] = rock_labels
    edm_df["subgenre"] = edm_labels

    print(rock_labels.isna().mean())
    print(rock_labels.loc[rock_split == "training"].value_counts())

    print(edm_labels.isna().mean())
    print(edm_labels.loc[edm_split == "training"].value_counts())

    return rock_df, edm_df





    # print(row[("track", "genre_top")])
    # for gid in genreidx:
    #     print(genre.loc[gid, "title"], genre.loc[gid, "parent"])

build_subgenres(tracks)



