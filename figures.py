# creating bar plots for presentation/paper:

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from scipy.stats import ttest_ind_from_stats

# -----------------------------
# Load CSVs
# -----------------------------
df2 = pd.read_csv("/argusdata4/sarah.teitz/classification/t2_8_labeled/GEM_multiple_classification/summary_mean_std.csv") # T2
df1 = pd.read_csv("/argusdata4/sarah.teitz/classification/t1_8_labeled/GEM_multiple_classification/summary_mean_std.csv") # T1
df3 = pd.read_csv("/argusdata4/sarah.teitz/classification/no_modality_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")

metric = 'precision(PPV)'
metric_title = "PPV"

#-------------------
# plot
#---------------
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
#
# a = df1[["class", metric]].copy()
# b = df2[["class", metric]].copy()
# c = df3[["class", metric]].copy()
#
# #---------------------------Weighted AUPRC - added ----------
#
# # new_row_A = pd.DataFrame({
# #     "class": ["Weighted AP"],
# #     metric: ["0.6641 ± 0.0111"]
# # })
# #
# # new_row_B = pd.DataFrame({
# #     "class": ["Weighted AP"],
# #     metric: ["0.67316 ± 0.0151"]
# # })
# #
# # new_row_C = pd.DataFrame({
# #     "class": ["Weighted AP"],
# #     metric: ["0.6810 ± 0.0151"]
# # })
# #
# # a = pd.concat([a, new_row_A], ignore_index=True)
# # b = pd.concat([b, new_row_B], ignore_index=True)
# # c = pd.concat([c, new_row_C], ignore_index=True)
# #
# # external_class = "Weighted AP"
# #-----------------------
#
# a[f"{metric}_mean"], a[f"{metric}_std"] = split_mean_std(a[metric])
# b[f"{metric}_mean"], b[f"{metric}_std"] = split_mean_std(b[metric])
#
# merged = pd.merge(
#     a,
#     b,
#     on="class",
#     how="outer",
#     suffixes=("_A", "_B")
# )
#
# mean_A = f"{metric}_mean_A"
# mean_B = f"{metric}_mean_B"
# merged["max_score"] = merged[[mean_A, mean_B]].max(axis=1)
#
# merged = merged.sort_values(
#     by=["max_score"],
#     ascending=[False]
# ).reset_index(drop=True)


# Create abbreviated labels
abbr = {
    "Ileum inflammation": "Inflammation",
    "Ileum fistula": "Fistula",
    "Ileum stenosis": "Stenosis",
    "Ileum comb sign": "Comb Sign",
    "Ileum wall thickness": "Wall \nThickness",
    "Ileum wall enhancement": "Wall \nEnhancement",
    "Ileum pre stenotic dil": "Pre-Stenotic \nDilation",
    "Ileum mesenteric edema OR fat stranding": "Mesenteric Edema/\nFat Stranding",
}

# merged["short_class"] = merged["class"].map(abbr)
# # -----------------------------
# # Plot
# # -----------------------------
# x = np.arange(len(merged))
# width = 0.4
#
# fig, ax = plt.subplots(figsize=(14, 7))
#
# ax.bar(
#     x - width/2,
#     merged[f"{metric}_mean_A"],
#     width,
#     yerr=merged[f"{metric}_std_A"],
#     capsize=5,
#     color="#8B0000",
#     label="T1 single contrast model",
#     alpha=0.9
# )
#
# ax.bar(
#     x + width/2,
#     merged[f"{metric}_mean_B"],
#     width,
#     yerr=merged[f"{metric}_std_B"],
#     capsize=5,
#     color="#003366",
#     label="T2 single contrast model",
#     alpha=0.9
# )
#
# ax.set_title(
#     f"{metric_title} Score Comparison Across Ileum Classes",
#     fontsize=20,
#     fontweight="bold",
#     pad=15
# )
#
# ax.set_ylabel(f"{metric_title} Score", fontsize=14)
#
# ax.set_xticks(x)
# ax.set_xticklabels(
#     merged["short_class"],
#     rotation=0,
#     ha="center",
#     fontsize=14
# )
#
# # ax.set_ylim(0, 1)
# ax.tick_params(axis='y', labelsize=14)
#
# ax.legend(fontsize = 14)
# ax.grid(axis="y", linestyle="--", alpha=0.3)
#
# plt.tight_layout()
#
#
# # Save figure
# plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_comparison.png", dpi=300)
# plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_comparison.pdf")
#
#
# #=========================combined contrast!
# merged_ab = pd.merge(
#     a,
#     b,
#     on="class",
#     how="outer",
#     suffixes=("_A", "_B")
# )
#
# mean_A = f"{metric}_mean_A"
# mean_B = f"{metric}_mean_B"
# std_A = f"{metric}_std_A"
# std_B = f"{metric}_std_B"
#
# # choose T1 only if it exists and is >= T2
# use_T1 = (
#     merged_ab[mean_A].notna()
#     & (
#         merged_ab[mean_B].isna()
#         | (merged_ab[mean_A] > merged_ab[mean_B])
#     )
# )
#
# merged_ab["best_mean"] = np.where(
#     use_T1,
#     merged_ab[mean_A],
#     merged_ab[mean_B]
# )
#
# merged_ab["best_std"] = np.where(
#     use_T1,
#     merged_ab[std_A],
#     merged_ab[std_B]
# )
#
# merged_ab["best_source"] = np.where(
#     use_T1,
#     "T1",
#     "T2"
# )
#
# best_ab = merged_ab[
#     ["class", "best_mean", "best_std", "best_source"]
# ].copy()
#
# # c = df3[["class", metric]].copy()
#
# c[f"{metric}_mean"], c[f"{metric}_std"] = split_mean_std(c[metric])
#
#
#
# combined = c[["class", f"{metric}_mean", f"{metric}_std"]].rename(
#     columns={
#         f"{metric}_mean": "combined_mean",
#         f"{metric}_std": "combined_std"
#     }
# )
#
# plot_df = pd.merge(
#     best_ab,
#     combined,
#     on="class",
#     how="outer"
# )
#
# plot_df["avg_score"] = plot_df[
#     ["best_mean", "combined_mean"]
# ].mean(axis=1)
# #
# # plot_df["sort_priority"] = np.where(
# #     plot_df["class"] == external_class,
# #     0,
# #     1
# # )
# #
# # plot_df = plot_df.sort_values(
# #     by=["sort_priority", "avg_score"],
# #     ascending=[True, False]
# # ).reset_index(drop=True)
# #
# # plot_df = plot_df.drop(columns=["sort_priority"])
#
# plot_df = plot_df.sort_values(
#     "avg_score",
#     ascending=False
# ).reset_index(drop=True)
#
# plot_df["short_class"] = plot_df["class"].replace(abbr)
#
# x = np.arange(len(plot_df))
# width = 0.4
#
# fig, ax = plt.subplots(figsize=(16, 8))
#
# best_colors = np.where(
#     plot_df["best_source"] == "T1",
#     "#8B0000", #red
#     "navy" # blue
# )
#
# ax.bar(
#     x - width/2,
#     plot_df["best_mean"],
#     width,
#     yerr=plot_df["best_std"],
#     color=best_colors,
#     capsize=5,
#     # label="Best separate model"
# )
#
# # ax.bar(
# #     x - width/2,
# #     plot_df["best_mean"],
# #     width,
# #     yerr=plot_df["best_std"],
# #     capsize=5,
# #     color="",
# #     label="Best separate model"
# # )
#
# ax.bar(
#     x + width/2,
#     plot_df["combined_mean"],
#     width,
#     yerr=plot_df["combined_std"],
#     capsize=5,
#     color="indigo", # purple
#     # label="Combined model"
# )
#
# # ax.set_ylim(0, 1)
# ax.set_title(f"{metric_title} Comparison: Best Separate Model vs Combined Model", fontsize=18)
# ax.set_ylabel(metric_title, fontsize=14)
#
# ax.set_xticks(x)
# ax.set_xticklabels(
#     plot_df["short_class"],
#     rotation=0,
#     ha="center",
#     fontsize=14)
# legend_elements = [
#     Patch(facecolor="#8B0000", label="Best separate (T1)"),
#     Patch(facecolor="navy", label="Best separate (T2)"),
#     Patch(facecolor="indigo", label="Combined model")
# ]
# ax.legend(handles=legend_elements,fontsize=14)
# ax.grid(axis="y", linestyle="--", alpha=0.3)
# ax.tick_params(axis='y', labelsize=14)
#
# plt.tight_layout()
#
# plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_combined_comparison.png", dpi=300)
# plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_combined_comparison.pdf")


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
    label="No Modality Weighting",
    alpha=0.9
)

ax.bar(
    x - 0.5*width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=5,
    color="#C44E52",  # Red
    label="Linear Weighting",
    alpha=0.9
)

ax.bar(
    x + 0.5*width,
    merged[f"{metric}_mean_C"],
    width,
    yerr=merged[f"{metric}_std_C"],
    capsize=5,
    color="#55A868",  # Green
    label="Learned Modality Weighting",
    alpha=0.9
)

ax.bar(
    x + 1.5*width,
    merged[f"{metric}_mean_D"],
    width,
    yerr=merged[f"{metric}_std_D"],
    capsize=5,
    color="#8172B2",  # Purple
    label="Attention Based Weighting",
    alpha=0.9
)

ax.set_title(
    f"{metric_title} Score Comparison Across Modality Weighting",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} Score", fontsize=18)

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
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_modality_comparison.png", dpi=300)
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_modality_comparison.pdf")

print_significant_best_models(merged=merged,
    metric=metric,
    model_names= ["A", "B", "C", "D"],
    n=5,        # replace with your number of folds/runs
    alpha=0.05
)
print('')
print('end of modality comparision, next is contrast')

# --------------- comparison of T1 T2 and no modality multi contrast -------------:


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
    label="Combined contrast without modality weighting",
    alpha=0.9
)


ax.set_title(
    f"{metric_title} Score Comparison Between Single To Combined Contrast Models",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} Score", fontsize=18)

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
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_contrast_comparison.png", dpi=300)
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_contrast_comparison.pdf")

print_significant_best_models(merged=merged,
    metric=metric,
    model_names= ["A", "B", "C"],
    n=5,        # replace with your number of folds/runs
    alpha=0.05
)



# ----------------------
dfmodality = pd.read_csv("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
dffeature = pd.read_csv("/argusdata4/sarah.teitz/classification/feature_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv")
a = dfmodality[["class", metric]].copy()
b = dffeature[["class", metric]].copy()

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
    label="modality attention",
    alpha=0.9
)

ax.bar(
    x - 0.5*width,
    merged[f"{metric}_mean_B"],
    width,
    yerr=merged[f"{metric}_std_B"],
    capsize=5,
    color="#C44E52",  # Red
    label="feature attention",
    alpha=0.9
)

ax.set_title(
    f"{metric_title} Score Comparison attention weights",
    fontsize=20,
    fontweight="bold",
    pad=15
)

ax.set_ylabel(f"{metric_title} Score", fontsize=18)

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
plt.savefig(f"/argusdata4/sarah.teitz/figures/{metric}_attention_comparison.png", dpi=300)