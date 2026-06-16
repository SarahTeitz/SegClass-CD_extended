# check a few things here:
# # 1. check and see that the distribution of classes in the folds is equal
# # 2. to check that we have a large a mount of cor_p2_bh or 130 (T1) images that match what we have in t2.
# # might even create a new pickle for the T1 images (just need images that match, do not need segmentation due to dilation)
#
# # imports:
# import pandas as pd
# import pickle
# import numpy as np
# import sqlite3
# import json
# from pathlib import Path
#
# # 1. sanity check for folds:
# # load the folds:
# with open('/argusdata4/sarah.teitz/data/classification/ileum_splits_5folds.pkl', 'rb') as f:
#     splits = pickle.load(f)
#
# # for each fold, check frequency:
# for foldnum, fold in enumerate(splits["folds"]):
#     train_ids, train_labels = fold['train']
#     val_ids, val_labels = fold['val']
#
#     val_labels_np = np.array(val_labels)
#     train_labels_np = np.array(train_labels)
#
#     names = ['Ileum inflammation',
#             'Ileum fistula',
#             'Ileum mesenteric edema OR fat stranding',
#             'Ileum stenosis',
#             'Ileum dwi',
#             'Ileum comb sign',
#             'Ileum wall thickness',
#             'Ileum wall enhancement',
#             'Ileum pre stenotic dil']
#
#     total_array = np.vstack((train_labels_np, val_labels_np))
#     total = total_array.sum(axis=0)
#     val_freq = val_labels_np.sum(axis=0)/total
#     train_freq = train_labels_np.sum(axis=0)/total
#
#
#     # print the results in an Excel sheet in data:
#     df = pd.DataFrame(
#         {
#             "class": names,
#             "validation freq": val_freq,
#             'train freq': train_freq,
#
#         },
#         index=names,
#     )
#
#     df.to_csv(f"/argusdata4/sarah.teitz/data/classification/sanity_check_folds/{foldnum}.csv", index=False)
#
# # 2. check t1 images:
# EPIIRN_REPORTS_DB = r"/tcmldrive/databases/EPIIRN/epirn_reports_v2.db"
# EPIIRN_CONFIG     = r"/tcmldrive/databases/EPIIRN/config.json"
# OUT_CSV           = r"/argusdata4/sarah.teitz/data/classification/t1_images.csv"
#
# # Load folder mapping
# with open(EPIIRN_CONFIG, "r") as f:
#     folders = json.load(f)["folders"]
#
# # Query (make INNER JOIN explicit and qualify columns)
# sql = """
# SELECT DISTINCT
#     r.accession_number,
#     d.relpath,
#     d.series_description,
#     d.source,
#     d.series_id,
#     d.study_date
# FROM reports AS r
# INNER JOIN dicoms AS d
#     ON r.accession_number = d.accession_number
# WHERE LOWER(d.source) LIKE '%mor%'
#   AND d.modality != 'CT'
# """
#
# # Read from SQLite
# with sqlite3.connect(EPIIRN_REPORTS_DB) as conn:
#     df = pd.read_sql(sql, conn)  # you could add parse_dates=["study_date"] if desired
#
# # Build full path (vectorized; avoids Python loop)
# base = df["source"].map(folders)                   # may produce NaN for unknown sources
# rel  = df["relpath"].fillna("").astype(str)
#
# df["fullpath"] = (
#     base.fillna("")                                # unknown sources → empty base
#         .str.rstrip("/\\") + "/" + rel.str.lstrip("/\\")
# )
#
# # (Optional) drop rows where base folder is missing
# df = df[df["source"].isin(folders.keys())].copy()
#
# # Save
# Path(OUT_CSV).parent.mkdir(parents=True, exist_ok=True)
# df.to_csv(OUT_CSV, index=False)

# import os
# from pathlib import Path
# import SimpleITK as sitk
#
# images_dir = Path('/argusdata4/sarah.teitz/nnUnet/nnUNet_raw/Dataset013_EPIT1/imagesTr/')
# labels_dir = Path('/argusdata4/sarah.teitz/nnUnet/nnUNet_raw/Dataset013_EPIT1/labelsTr/')
#
# for img_path in images_dir.glob("*.nii.gz"):
#     # base name without .nii.gz
#     base = img_path.name[:-7]
#
#     # expected matching label file
#     label_path = labels_dir / f"{base}.nii.gz"
#     if not label_path.exists():
#         print(f"Skipping {img_path.name}: no matching label found at {label_path.name}")
#         continue
#
#     # output name with _0000 suffix
#     out_path = images_dir / f"{base}_0000.nii.gz"
#
#     # read image and reference label
#     image = sitk.ReadImage(str(img_path))
#     label = sitk.ReadImage(str(label_path))
#
#     # # resample image onto label geometry
#     # resampled = sitk.Resample(
#     #     image,
#     #     label,                      # reference image defines size/spacing/origin/direction
#     #     sitk.Transform(),          # identity transform
#     #     sitk.sitkLinear,           # good for intensity images
#     #     image.GetOrigin(),
#     #     image.GetSpacing(),
#     #     image.GetDirection(),
#     #     0.0,
#     #     image.GetPixelID()
#     # )
#
#     # safer alternative that explicitly copies label geometry:
#     resampled = sitk.Resample(
#         image,
#         label,
#         sitk.Transform(),
#         sitk.sitkLinear,
#         0.0,
#         image.GetPixelID()
#     )
#
#     sitk.WriteImage(resampled, str(out_path))
#     print(f"Wrote: {out_path}")

# import SimpleITK as sitk
# import numpy as np
# from pathlib import Path
#
# label_path = "/argusdata4/sarah.teitz/nnUnet/nnUNet_raw/Dataset013_EPIT1/labelsTr/SRMM000002244762.nii.gz"
#
# img = sitk.ReadImage(label_path)
# arr = sitk.GetArrayFromImage(img)
#
# # convert to int
# arr = arr.astype(np.int64)
#
# # fix invalid label (8 → 0)
# arr[arr == 8] = 0
#
# print("New labels:", np.unique(arr))
#
# fixed_img = sitk.GetImageFromArray(arr)
# fixed_img.CopyInformation(img)
#
# # sitk.WriteImage(fixed_img, label_path)
# import pandas as pd
# import numpy as np
# from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
# import nibabel as nib            # or SimpleITK if you prefer
# from pathlib import Path
# import pickle
# from sklearn.model_selection import StratifiedKFold
# df = pd.read_csv("/argusdata4/sarah.teitz/data/classification/t1_ileum_filtered_labels.csv")
# df = df.set_index("accession_number")          # index is now patient_id
# patient_ids = df.index.to_list()         # ["S001","S002",...]
# labels      = df.iloc[:, :].values.astype(np.float32)  # shape (N, C)
# print(len(labels[0]))
#
# # === 2) Stratified split (multi-label) ===
# X = np.array(patient_ids)
# Y = labels
#
# skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
#
# splits = {"folds": []}
#
# # Generate the splits and store them in the 'splits' dictionary
# for fold, (train_idx, val_idx) in enumerate(skf.split(X, Y.argmax(axis=1))):  # Use argmax to handle multi-label
#     print(f"Processing fold {fold + 1}")
#
#     # Get the training and validation data for this fold
#     val_X, val_Y = X[val_idx], Y[val_idx]
#
#     # Get the training data by excluding the validation set
#     train_X, train_Y = X[train_idx], Y[train_idx]
#
#     # Store each fold's splits (train, val)
#     fold_data = {
#         "train": (train_X, train_Y),
#         "val": (val_X, val_Y),
#     }
#
#     splits["folds"].append(fold_data)
#
# with open('/argusdata4/sarah.teitz/data/classification/t1_splits_5folds.pkl', 'wb') as f:
#     pickle.dump(splits, f)

import pandas as pd
from scipy.stats import f_oneway, kruskal

df = pd.read_csv("/argusdata4/sarah.teitz/data/classification/t1_t2_ileum_filtered_labels.csv")

labels = df.drop(columns=["accession_number"])

cooccur = labels.T.dot(labels)

print(cooccur)

corr = labels.corr()

print(corr.round(2))

from scipy.stats import chi2_contingency
import itertools

for a, b in itertools.combinations(labels.columns, 2):
    table = pd.crosstab(labels[a], labels[b])

    chi2, p, _, _ = chi2_contingency(table)

    if p < 0.0001:
        print(f"{a} <-> {b}: p={p:.4g}")

from sklearn.metrics import mutual_info_score
import itertools

for a, b in itertools.combinations(labels.columns, 2):
    mi = mutual_info_score(labels[a], labels[b])

    if mi > 0.15:
        print(f"{a} <-> {b}: MI={mi:.4f}")

