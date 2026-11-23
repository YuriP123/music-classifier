import numpy as np
import pandas as pd
import pytest

from src.data import make_splits
from src.features import feature_column_names
from src.utils import get_audio_path
from src.evaluate import precisionAtK
from tests.test_splits import _toy_dataset

def test_precision_15():
    # toy dataset first
    x_ref = np.arange(3, dtype=np.float32)
    assert(train_artists).isdisjoint(test_artists)
    results = precisionAtK(test_artists)
