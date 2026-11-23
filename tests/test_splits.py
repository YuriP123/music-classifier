import numpy as np
import pandas as pd
import pytest

from src.data import make_splits
from src.features import feature_column_names
from src.utils import get_audio_path
from src.evaluate import precisionAtK


def _toy_dataset(*, leak: bool) -> tuple[pd.DataFrame, list[str]]:
    cols = feature_column_names()
    rng = np.random.default_rng(0)
    n = 12
    df = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols)
    df["track_id"] = np.arange(n)
    df["genre"] = ["Rock", "Pop"] * (n // 2)
    df["fma_split"] = ["training"] * 4 + ["validation"] * 4 + ["test"] * 4
    if leak:
        # Artist 1 appears in both training and test.
        df["artist_id"] = [1, 1, 1, 1, 2, 2, 2, 2, 1, 3, 3, 3]
    else:
        df["artist_id"] = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    return df, cols


def test_make_splits_rejects_artist_leakage():
    dataset, cols = _toy_dataset(leak=True)
    with pytest.raises(AssertionError):
        make_splits(dataset, cols)


def test_make_splits_is_artist_disjoint_and_sized():
    dataset, cols = _toy_dataset(leak=False)
    splits = make_splits(dataset, cols)

    train_artists = set(dataset.loc[splits.train_mask, "artist_id"])
    test_artists = set(dataset.loc[splits.test_mask, "artist_id"])
    assert train_artists.isdisjoint(test_artists)

    assert splits.Xtrain.shape == (4, 84)
    assert splits.Xval.shape == (4, 84)
    assert splits.Xtest.shape == (4, 84)
    assert splits.dev_mask.sum() == splits.train_mask.sum() + splits.val_mask.sum()


def test_label_encoder_round_trip():
    dataset, cols = _toy_dataset(leak=False)
    splits = make_splits(dataset, cols)
    recovered = splits.label_encoder.inverse_transform(splits.y_enc)
    np.testing.assert_array_equal(recovered, splits.y)


def test_get_audio_path_matches_fma_layout():
    path = get_audio_path("/data/fma_medium", 2)
    assert path.replace("\\", "/").endswith("000/000002.mp3")
