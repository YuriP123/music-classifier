"""
Calculate precisionAtK across all 3 feature-sets of maest
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import OUTPUTS_DIR
from src.data import build_dataset, make_splits
from src.evaluate import precisionAtK
from src.utils import get_series

MAEST_DIR = OUTPUTS_DIR / "embeddings" / "maest"

def evaluate(Xtrain, Ytrain, Xtest, Ytest, class_names, name) -> tuple[pd.Series, float]:
    result = pd.Series(precisionAtK(Xtest, Ytest, Xtrain, Ytrain, 10))
    micro = result.mean()
    pergenre = result.groupby(Ytest).mean()
    if not isinstance(pergenre, pd.Series):
        raise TypeError("expected one mean per genre")
    class_names = np.asarray(class_names)
    pergenre.index = pd.Index(class_names[pergenre.index.to_numpy()])
    macro = pergenre.mean()
    print(f"precision@10 from {name} | micro {micro:.3f} | macro {macro:.3f}")
    return pergenre, result.mean()


def compare_precision():
    dataset, feature_cols = build_dataset()
    maest_ids = np.load(MAEST_DIR / "maest_ids.npy")
    in_maest = get_series(dataset,"track_id").isin(maest_ids)
    aligned = dataset.loc[in_maest]
    print(f"{in_maest.sum():,} of {len(dataset):,} tracks have MAEST embeddings")

    maest_pos = pd.Series(np.arange(len(maest_ids)), index=maest_ids)
    rows = maest_pos.loc[aligned["track_id"]].to_numpy()
    if not np.array_equal(maest_ids[rows], aligned["track_id"].to_numpy()):
        raise RuntimeError("MAEST rows are not aligned with the dataset")
    splits = make_splits(aligned,feature_cols)
    class_names = np.asarray(splits.label_encoder.classes_)

    results = {"84 features": evaluate(splits.Xtrain, splits.Ytrain, splits.Xtest, splits.Ytest, class_names, "84 features")}
    for layer in ("l7", "l12"):
        X = np.load(MAEST_DIR / f"maest_{layer}.npy")[rows]
        scaler = StandardScaler().fit(X[splits.train_mask])
        Xtrain = scaler.transform(X[splits.train_mask])
        Xtest = scaler.transform(X[splits.test_mask])
        results[f"MAEST {layer}"] = evaluate(Xtrain,splits.Ytrain,Xtest,splits.Ytest,class_names, "MAEST")

    per_genre = {name: pg for name, (pg, _) in results.items()}
    micro = {name: m for name, (_, m) in results.items()}

    table = pd.DataFrame(per_genre)
    table = table.sort_values("84 features")
    table.loc["macro"] = table.mean()
    table.loc["micro"] = pd.Series(micro)
    print(table.round(3).to_string())


if __name__ == "__main__":
    compare_precision()

