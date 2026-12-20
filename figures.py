# creating bar plots for presentation/paper/thesis:

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_ind_from_stats

# -----------------------------
# Decide which metric you are looking at
# -----------------------------
metric = 'cohen_kappa'
metric_title = "Cohen's κ"

#-------------------
# functions
#---------------
def create_model_label_table(
    merged,
    metric,
    model_names,
    output_path,
):
    """
    Create a table where:
      - rows are models
      - columns are labels
      - cells contain "mean ± std"
    """

    table = pd.DataFrame(index=model_names.values())

    for _, row in merged.iterrows():
        label = row["class"]

        # Use abbreviated labels when available
        if "short_class" in merged.columns:
            label = row["short_class"]

        # Remove line breaks from CSV column names
        label = label.replace("\n", " ")

        for suffix, model_name in model_names.items():
            mean = row[f"{metric}_mean_{suffix}"]
            std = row[f"{metric}_std_{suffix}"]

            table.loc[model_name, label] = f"{mean:.4f} ± {std:.4f}"

    table.index.name = "Model"
    table.to_csv(output_path, encoding="utf-8-sig")

    print(f"Saved table to: {output_path}")

    return table

def split_mean_std(series):
    parts = series.str.split("±", expand=True)
    mean = parts[0].str.strip().astype(float)
    std = parts[1].str.strip().astype(float)
    return mean, std

def print_significant_best_models(
    merged,
    metric,
    n,
    model_names=None,
    alpha=0.05,
    class_col="class",
):
    if model_names is None:
        prefix = f"{metric}_mean_"
        model_names = [
            col.replace(prefix, "")
            for col in merged.columns
            if col.startswith(prefix)
        ]

    for _, row in merged.iterrows():
        cls = row[class_col]

        means = {m: row[f"{metric}_mean_{m}"] for m in model_names}
        stds = {m: row[f"{metric}_std_{m}"] for m in model_names}

        best = max(model_names, key=lambda m: means[m])

        print(f"\nClass: {cls}")
        print(f"Best mean model: {best} ({means[best]:.4f})")

        significant_vs_all = True

        for other in model_names:
            if other == best:
                continue

            t_stat, p = ttest_ind_from_stats(
                mean1=means[best],
                std1=stds[best],
                nobs1=n,
                mean2=means[other],
                std2=stds[other],
                nobs2=n,
                equal_var=False,
            )

            is_sig = p < alpha

            print(
                f"  Tested {best} vs {other}: "
                f"t={t_stat:.4f}, p={p:.4g}, "
                f"significant={is_sig}"
            )

            if not is_sig:
                significant_vs_all = False

        if significant_vs_all:
            print(f"  Result: {best} is significantly better than all others")
        else:
            print(f"  Result: no significantly best model")

# Create abbreviated labels
abbr = {
    "Ileum inflammation": "Inflammation",
    "Ileum fistula": "Fistula",
    "Ileum stenosis": "Stenosis",
    "Ileum comb sign": "Comb sign",
    "Ileum wall thickness": "Wall \nthickness",
    "Ileum wall enhancement": "Wall \nenhancement",
    "Ileum pre stenotic dil": "Pre-stenotic \ndilation",
    "Ileum mesenteric edema OR fat stranding": "Mesenteric edema/\nfat stranding",
}

desired_order = [
    "Ileum wall thickness",
    "Ileum wall enhancement",
    "Ileum inflammation",
    "Ileum stenosis",
    "Ileum pre stenotic dil",
    "Ileum comb sign",
    "Ileum fistula",
    "Ileum mesenteric edema OR fat stranding",
]

# ------------ modality weighting comparision ---------:
# no modality weighting:
dfnon = pd.read_csv("/argusdata4/sarah.teitz/classification/no_modality_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv") # fixed
# linear per class weighting:
dflinear = pd.read_csv("/argusdata4/sarah.teitz/classification/linear_perclass_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
# learned weighting per class:
dflearned = pd.read_csv("/argusdata4/sarah.teitz/classification/perclass_learnedmod_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
# attention based weighting:
dfattention = pd.read_csv("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")

a = dfnon[["class", metric]].copy()
b = dflinear[["class", metric]].copy()
c = dflearned[["class", metric]].copy()
d = dfattention[["class", metric]].copy()

a[f"{metric}_mean"], a[f"{metric}_std"] = split_mean_std(a[metric])
b[f"{metric}_mean"], b[f"{metric}_std"] = split_mean_std(b[metric])
c[f"{metric}_mean"], c[f"{metric}_std"] = split_mean_std(c[metric])
d[f"{metric}_mean"], d[f"{metric}_std"] = split_mean_std(d[metric])

a = a.rename(columns={
    f"{metric}_mean": f"{metric}_mean_A",
    f"{metric}_std": f"{metric}_std_A"
})[["class", f"{metric}_mean_A", f"{metric}_std_A"]]

b = b.rename(columns={
    f"{metric}_mean": f"{metric}_mean_B",
    f"{metric}_std": f"{metric}_std_B"
})[["class", f"{metric}_mean_B", f"{metric}_std_B"]]

c = c.rename(columns={
    f"{metric}_mean": f"{metric}_mean_C",
    f"{metric}_std": f"{metric}_std_C"
})[["class", f"{metric}_mean_C", f"{metric}_std_C"]]

d = d.rename(columns={
    f"{metric}_mean": f"{metric}_mean_D",
    f"{metric}_std": f"{metric}_std_D"
})[["class", f"{metric}_mean_D", f"{metric}_std_D"]]

merged = (
    a.merge(b, on="class", how="inner")
     .merge(c, on="class", how="inner")
     .merge(d, on="class", how="inner")
)

mean_cols = [
    f"{metric}_mean_A",
    f"{metric}_mean_B",
    f"{metric}_mean_C",
    f"{metric}_mean_D"
]

merged["class"] = pd.Categorical(
    merged["class"],
    categories=desired_order,
    ordered=True
)

merged = merged.sort_values("class").reset_index(drop=True)

merged["short_class"] = merged["class"].astype(str).replace(abbr)
# -----------------------------
# Plot
# -----------------------------
x = np.arange(len(merged))
width = 0.4

fig, ax = plt.subplots(figsize=(16, 8))

width = 0.2

ax.bar(
    x - 1.5*width,
    merged[f"{metric}_mean_A"],
    width,
    yerr=merged[f"{metric}_std_A"],
    capsize=5,
    color="#4C72B0",  # Blue
    label="No explicit weighting",
    alpha=0.9
)

ax.bar(
    x - 0.5*width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=5,
    color="#C44E52",  # Red
    label="Linear weighting",
    alpha=0.9
)

ax.bar(
    x + 0.5*width,
    merged[f"{metric}_mean_C"],
    width,
    yerr=merged[f"{metric}_std_C"],
    capsize=5,
    color="#55A868",  # Green
    label="Learned weighting",
    alpha=0.9
)

ax.bar(
    x + 1.5*width,
    merged[f"{metric}_mean_D"],
    width,
    yerr=merged[f"{metric}_std_D"],
    capsize=5,
    color="#8172B2",  # Purple
    label="Attention-based weighting",
    alpha=0.9
)

ax.set_title(
    f"{metric_title} comparison across modality weighting",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} score", fontsize=18)

ax.set_xticks(x)
ax.set_xticklabels(
    merged["short_class"],
    rotation=0,
    ha="center",
    fontsize=16
)

# ax.set_ylim(0, 1)
ax.tick_params(axis='y', labelsize=18)

ax.legend(fontsize = 18)
ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()


# Save figure
plt.savefig(f"/argusdata4/sarah.teitz/figures/modality/{metric}_modality_comparison.png", dpi=300)
plt.savefig(f"/argusdata4/sarah.teitz/figures/modality/{metric}_modality_comparison.pdf")

print_significant_best_models(merged=merged,
    metric=metric,
    model_names= ["A", "B", "C", "D"],
    n=5,        # replace with your number of folds/runs
    alpha=0.05
)

modality_model_names = {
    "A": "No modality weighting",
    "B": "Linear weighting",
    "C": "Learned weighting",
    "D": "Attention-based weighting",
}

modality_table = create_model_label_table(
    merged=merged,
    metric=metric,
    model_names=modality_model_names,
    output_path=(
        f"/argusdata4/sarah.teitz/figures/modality/"
        f"{metric}_modality_table.csv"
    ),
)

print('')
print('end of modality comparision, next is contrast')

# --------------- comparison of T1 T2 and no modality multi contrast -------------:
df2 = pd.read_csv("/argusdata4/sarah.teitz/classification/t2_8_labeled/GEM_multiple_classification/summary_mean_std.csv") # T2
df1 = pd.read_csv("/argusdata4/sarah.teitz/classification/t1_8_labeled/GEM_multiple_classification/summary_mean_std.csv") # T1
df3 = pd.read_csv("/argusdata4/sarah.teitz/classification/no_modality_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")

a = df1[["class", metric]].copy()
b = df2[["class", metric]].copy()
c = df3[["class", metric]].copy()

a[f"{metric}_mean"], a[f"{metric}_std"] = split_mean_std(a[metric])
b[f"{metric}_mean"], b[f"{metric}_std"] = split_mean_std(b[metric])
c[f"{metric}_mean"], c[f"{metric}_std"] = split_mean_std(c[metric])

a = a.rename(columns={
    f"{metric}_mean": f"{metric}_mean_A",
    f"{metric}_std": f"{metric}_std_A"
})[["class", f"{metric}_mean_A", f"{metric}_std_A"]]

b = b.rename(columns={
    f"{metric}_mean": f"{metric}_mean_B",
    f"{metric}_std": f"{metric}_std_B"
})[["class", f"{metric}_mean_B", f"{metric}_std_B"]]

c = c.rename(columns={
    f"{metric}_mean": f"{metric}_mean_C",
    f"{metric}_std": f"{metric}_std_C"
})[["class", f"{metric}_mean_C", f"{metric}_std_C"]]


merged = (
    a.merge(b, on="class", how="inner")
     .merge(c, on="class", how="inner")
)

mean_cols = [
    f"{metric}_mean_A",
    f"{metric}_mean_B",
    f"{metric}_mean_C",
]

merged["class"] = pd.Categorical(
    merged["class"],
    categories=desired_order,
    ordered=True
)

merged = merged.sort_values("class").reset_index(drop=True)

merged["short_class"] = merged["class"].astype(str).replace(abbr)
# -----------------------------
# Plot
# -----------------------------
x = np.arange(len(merged))
width = 0.4

fig, ax = plt.subplots(figsize=(16, 8))

width = 0.2

ax.bar(
    x - 1.5*width,
    merged[f"{metric}_mean_A"],
    width,
    yerr=merged[f"{metric}_std_A"],
    capsize=5,
    color="#4C72B0",  # Blue
    label="T1",
    alpha=0.9
)

ax.bar(
    x - 0.5*width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=5,
    color="#C44E52",  # Red
    label="T2",
    alpha=0.9
)

ax.bar(
    x + 0.5*width,
    merged[f"{metric}_mean_C"],
    width,
    yerr=merged[f"{metric}_std_C"],
    capsize=5,
    color="#55A868",  # Green
    label="Multi-contrast, no explicit weighting",
    alpha=0.9
)


ax.set_title(
    f"{metric_title} comparison between single- and multi-contrast models", #
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} score", fontsize=18)

ax.set_xticks(x)
ax.set_xticklabels(
    merged["short_class"],
    rotation=0,
    ha="center",
    fontsize=18
)

# ax.set_ylim(0, 1)
ax.tick_params(axis='y', labelsize=18)

ax.legend(fontsize = 18)
ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()


# Save figure
plt.savefig(f"/argusdata4/sarah.teitz/figures/contrast/{metric}_contrast_comparison.png", dpi=300)
plt.savefig(f"/argusdata4/sarah.teitz/figures/contrast/{metric}_contrast_comparison.pdf")

print_significant_best_models(merged=merged,
    metric=metric,
    model_names= ["A", "B", "C"],
    n=5,        # replace with your number of folds/runs
    alpha=0.05
)

contrast_model_names = {
    "A": "T1",
    "B": "T2",
    "C": "Multi-Contrast, no explicit weighting",
}

contrast_table = create_model_label_table(
    merged=merged,
    metric=metric,
    model_names=contrast_model_names,
    output_path=(
        f"/argusdata4/sarah.teitz/figures/contrast/"
        f"{metric}_contrast_table.csv"
    ),
)


# # ---------------------- segmentation-guided -------- ##
dfsegment = pd.read_csv("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dfwholeimage = pd.read_csv("/argusdata4/sarah.teitz/classification/no_seg_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
a = dfsegment[["class", metric]].copy()
b = dfwholeimage[["class", metric]].copy()

a[f"{metric}_mean"], a[f"{metric}_std"] = split_mean_std(a[metric])
b[f"{metric}_mean"], b[f"{metric}_std"] = split_mean_std(b[metric])


a = a.rename(columns={
    f"{metric}_mean": f"{metric}_mean_A",
    f"{metric}_std": f"{metric}_std_A"
})[["class", f"{metric}_mean_A", f"{metric}_std_A"]]

b = b.rename(columns={
    f"{metric}_mean": f"{metric}_mean_B",
    f"{metric}_std": f"{metric}_std_B"
})[["class", f"{metric}_mean_B", f"{metric}_std_B"]]



merged = (
    a.merge(b, on="class", how="inner")
)

mean_cols = [
    f"{metric}_mean_A",
    f"{metric}_mean_B",
]

merged["class"] = pd.Categorical(
    merged["class"],
    categories=desired_order,
    ordered=True
)

merged = merged.sort_values("class").reset_index(drop=True)

merged["short_class"] = merged["class"].astype(str).replace(abbr)
# -----------------------------
# Plot
# -----------------------------
x = np.arange(len(merged))
width = 0.4

fig, ax = plt.subplots(figsize=(16, 8))

width = 0.2

ax.bar(
    x - 1.5*width,
    merged[f"{metric}_mean_A"],
    width,
    yerr=merged[f"{metric}_std_A"],
    capsize=5,
    color="#4C72B0",  # Blue
    label="Segmentation-guided pooling",
    alpha=0.9
)

ax.bar(
    x - 0.5*width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=5,
    color="#C44E52",  # Red
    label="Whole-image pooling",
    alpha=0.9
)

ax.set_title(
    f"{metric_title} comparison between segmentation-guided and whole-image pooling",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} score", fontsize=18)

ax.set_xticks(x)
ax.set_xticklabels(
    merged["short_class"],
    rotation=0,
    ha="center",
    fontsize=18
)

# ax.set_ylim(0, 1)
ax.tick_params(axis='y', labelsize=18)

ax.legend(fontsize = 18)
ax.grid(axis="y", linestyle="--", alpha=0.3)

plt.tight_layout()


# Save figure
plt.savefig(f"/argusdata4/sarah.teitz/figures/segmentation/{metric}_segmentation_pooling.png", dpi=300)
plt.savefig(f"/argusdata4/sarah.teitz/figures/segmentation/{metric}_segmentation_pooling.pdf")


### class imbalances ####


dfBCE = pd.read_csv("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dfweighted = pd.read_csv("/argusdata4/sarah.teitz/classification/weight_samp_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dfgam0 = pd.read_csv("/argusdata4/sarah.teitz/classification/focal_gam0_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dfgam1 = pd.read_csv("/argusdata4/sarah.teitz/classification/focal_gam1_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dfgam2 = pd.read_csv("/argusdata4/sarah.teitz/classification/focal_gam2_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")

a = dfBCE[["class", metric]].copy()
b = dfweighted[["class", metric]].copy()
c = dfgam0[["class", metric]].copy()
d = dfgam1[["class", metric]].copy()
e = dfgam2[["class", metric]].copy()

for df in [a, b, c, d, e]:
    df[f"{metric}_mean"], df[f"{metric}_std"] = split_mean_std(df[metric])


# -----------------------------
# Rename columns
# -----------------------------

a = a.rename(columns={
    f"{metric}_mean": f"{metric}_mean_A",
    f"{metric}_std": f"{metric}_std_A"
})[["class", f"{metric}_mean_A", f"{metric}_std_A"]]

b = b.rename(columns={
    f"{metric}_mean": f"{metric}_mean_B",
    f"{metric}_std": f"{metric}_std_B"
})[["class", f"{metric}_mean_B", f"{metric}_std_B"]]

c = c.rename(columns={
    f"{metric}_mean": f"{metric}_mean_C",
    f"{metric}_std": f"{metric}_std_C"
})[["class", f"{metric}_mean_C", f"{metric}_std_C"]]

d = d.rename(columns={
    f"{metric}_mean": f"{metric}_mean_D",
    f"{metric}_std": f"{metric}_std_D"
})[["class", f"{metric}_mean_D", f"{metric}_std_D"]]

e = e.rename(columns={
    f"{metric}_mean": f"{metric}_mean_E",
    f"{metric}_std": f"{metric}_std_E"
})[["class", f"{metric}_mean_E", f"{metric}_std_E"]]


# -----------------------------
# Merge all 5 models
# -----------------------------

merged = (
    a
    .merge(b, on="class", how="inner")
    .merge(c, on="class", how="inner")
    .merge(d, on="class", how="inner")
    .merge(e, on="class", how="inner")
)

mean_cols = [
    f"{metric}_mean_A",
    f"{metric}_mean_B",
    f"{metric}_mean_C",
    f"{metric}_mean_D",
    f"{metric}_mean_E",
]

merged["max_score"] = merged[mean_cols].max(axis=1)

merged = merged.sort_values(
    by="max_score",
    ascending=False
).reset_index(drop=True)

merged["short_class"] = merged["class"].replace(abbr)


# -----------------------------
# Plot
# -----------------------------

x = np.arange(len(merged))

width = 0.16

fig, ax = plt.subplots(figsize=(18, 8))

ax.bar(
    x - 2 * width,
    merged[f"{metric}_mean_A"],
    width,
    yerr=merged[f"{metric}_std_A"],
    capsize=4,
    color="#4C72B0",  # Blue
    label="BCE + positive weights",
    alpha=0.9
)

ax.bar(
    x - width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=4,
    color="#C44E52",  # Red
    label="Weighted sampling",
    alpha=0.9
)

ax.bar(
    x,
    merged[f"{metric}_mean_C"],
    width,
    yerr=merged[f"{metric}_std_C"],
    capsize=4,
    color="#55A868",  # Green
    label=r"Focal loss $\gamma=0$",
    alpha=0.9
)

ax.bar(
    x + width,
    merged[f"{metric}_mean_D"],
    width,
    yerr=merged[f"{metric}_std_D"],
    capsize=4,
    label=r"Focal loss $\gamma=1$",
    alpha=0.9
)

ax.bar(
    x + 2 * width,
    merged[f"{metric}_mean_E"],
    width,
    yerr=merged[f"{metric}_std_E"],
    capsize=4,
    label=r"Focal loss $\gamma=2$",
    alpha=0.9
)

ax.set_title(
    f"{metric_title} comparison between class imbalance mitigation strategies",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(
    f"{metric_title} score",
    fontsize=18
)

ax.set_xticks(x)

ax.set_xticklabels(
    merged["short_class"],
    rotation=0,
    ha="center",
    fontsize=18
)

ax.tick_params(
    axis="y",
    labelsize=18
)

ax.legend(
    fontsize=15
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.3
)


plt.tight_layout()

plt.savefig(
    f"/argusdata4/sarah.teitz/figures/{metric}_imbalance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_imbalance_comparison.pdf")

