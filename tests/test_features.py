import numpy as np

from src.config import SR
from src.features import extract_features, feature_column_names, summarize


def _sine(seconds: float = 2.0, freq: float = 440.0) -> np.ndarray:
    t = np.linspace(0, seconds, int(SR * seconds), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_feature_column_count_is_84():
    names = feature_column_names()
    assert len(names) == 84
    assert len(names) == len(set(names))


def test_extract_features_shape_and_finite():
    feats = extract_features(_sine(), SR)
    assert feats.shape == (84,)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()
    assert len(feature_column_names()) == feats.shape[0]


def test_summarize_concatenates_mean_and_std():
    frames = np.arange(12, dtype=np.float32).reshape(3, 4)
    out = summarize(frames)
    np.testing.assert_allclose(out[:3], frames.mean(axis=1))
    np.testing.assert_allclose(out[3:], frames.std(axis=1))
