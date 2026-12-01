from src.data import(
        build_dataset,
        make_splits,
)
from src.evaluate import precisionAtK
from src.utils import get_series
import pandas as pd
import numpy as np

def baseline_precision():
    dataset, feature_cols = build_dataset()
    splits = make_splits(dataset, feature_cols)
    result = pd.Series(precisionAtK(splits.Xtest, splits.Ytest, splits.Xtrain, splits.Ytrain,10))
    micro = result.mean()
    pergenre = result.groupby(splits.Ytest).mean()
    if not isinstance(pergenre, pd.Series):
        raise TypeError("expected one mean per genre")
    names = np.asarray(splits.label_encoder.classes_)
    pergenre.index = pd.Index(names[pergenre.index.to_numpy()])
    macro = pergenre.mean()
    print(f"precision@10 | micro {micro:.3f} | macro {macro:.3f}")
    print(pergenre.sort_values().to_string())

if __name__ == "__main__":
    baseline_precision()
