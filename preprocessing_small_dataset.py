# make a small subset of the data:

import pandas as pd
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from pathlib import Path
import pickle
from sklearn.model_selection import StratifiedKFold

df = pd.read_csv("/argusdata4/sarah.teitz/data/classification/ileum_filtered_labels.csv")
df = df.set_index("accession_number")          # index is now patient_id
patient_ids = df.index.to_list()         # ["S001","S002",...]
labels = df.iloc[:, :].values.astype(np.float32)  # shape (N, C)
print(len(labels[0]))

# === 2) Stratified split (multi-label) ===
X = np.array(patient_ids)
Y = labels

n_select = 128

msss = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=n_select/len(X), random_state=42
    )

# msss.split yields indices; we take the "test" side as our small TRAIN subset
# and the remainder as VAL.
(_, train_small_idx), = msss.split(X, Y)

# If rounding gave a few extra, trim to exactly n_select
if len(train_small_idx) > n_select:
    train_small_idx = train_small_idx[:n_select]

train_mask = np.zeros(len(X), dtype=bool)
train_mask[train_small_idx] = True
val_mask = train_mask.copy()

train_X, train_Y = X[train_mask], Y[train_mask]
val_X,   val_Y   = X[val_mask],   Y[val_mask]

print(f"Train subset: {len(train_X)}  |  Val: {len(val_X)}")

# === 3) Save in a single-fold pickle (same schema as before) ===
splits = {
    "folds": [
        {
            "train": (train_X, train_Y),
            "val":   (val_X,   val_Y),
        }
    ]
}

out_pkl = "/argusdata4/sarah.teitz/data/classification/ileum_subset_singlefold.pkl"
with open(out_pkl, "wb") as f:
    pickle.dump(splits, f)

print(f"Saved: {out_pkl}")