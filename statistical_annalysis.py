from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

MODEL_DIRS = {
    "T1": Path("/argusdata4/sarah.teitz/classification/t1_8_labeled/GEM_multiple_classification"),
    "T2": Path("/argusdata4/sarah.teitz/classification/t2_8_labeled/GEM_multiple_classification"),
    "Multi_no_weighting": Path(
        "/argusdata4/sarah.teitz/classification/no_modality_t12_0.0001_8_labeled/t1_t2_classification"
    ),
    "Linear": Path("/argusdata4/sarah.teitz/classification/linear_perclass_t12_0.0001_8_labeled/t1_t2_classification"),
    "Learned": Path("/argusdata4/sarah.teitz/classification/perclass_learnedmod_t12_0.0001_8_labeled/t1_t2_classification"),
    "Attention": Path("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification"),
# "Segmentation": Path("/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification"),
# "image": Path("/argusdata4/sarah.teitz/classification/no_seg_t12_0.0001_8_labeled/t1_t2_classification/"),
}

FOLDS = range(5)

statistics_dir = Path(
    "/argusdata4/sarah.teitz/figures/statistics" #/seg
)
statistics_dir.mkdir(parents=True, exist_ok=True)


def read_micro_metric(model_dir: Path, metric: str) -> list[float]:
    values = []

    for fold in FOLDS:
        file_path = model_dir / f"fold_{fold}" / "micro.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        df = pd.read_csv(file_path)

        # Handles tab-separated files if pandas initially reads only one column
        if len(df.columns) == 1:
            df = pd.read_csv(file_path, sep="\t")

        if metric not in df.columns:
            raise KeyError(
                f"Column '{metric}' not found in {file_path}.\n"
                f"Available columns: {df.columns.tolist()}"
            )

        values.append(float(df.loc[0, metric]))

    return values

def run_friedman(results_df: pd.DataFrame) -> tuple[float, float]:
    arrays = [
        results_df[column].to_numpy()
        for column in results_df.columns
    ]

    statistic, p_value = friedmanchisquare(*arrays)

    print("\nFriedman test")
    print(f"Statistic: {statistic:.4f}")
    print(f"p-value:   {p_value:.6f}")

    return statistic, p_value

def run_pairwise_wilcoxon(
    results_df: pd.DataFrame,
    correction: str = "holm"
) -> pd.DataFrame:

    rows = []

    for model_a, model_b in combinations(results_df.columns, 2):
        values_a = results_df[model_a].to_numpy()
        values_b = results_df[model_b].to_numpy()

        differences = values_a - values_b

        # Wilcoxon cannot test a pair if every difference is exactly zero
        if np.allclose(differences, 0):
            statistic = 0.0
            raw_p = 1.0
        else:
            statistic, raw_p = wilcoxon(
                values_a,
                values_b,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto"
            )

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_a": values_a.mean(),
            "mean_b": values_b.mean(),
            "mean_difference": differences.mean(),
            "wilcoxon_statistic": statistic,
            "raw_p": raw_p,
        })

    result_df = pd.DataFrame(rows)

    reject, corrected_p, _, _ = multipletests(
        result_df["raw_p"],
        alpha=0.05,
        method=correction
    )

    result_df["holm_corrected_p"] = corrected_p
    result_df["significant"] = reject

    return result_df.sort_values("holm_corrected_p")

def read_class_metric(
    model_dir: Path,
    class_name: str,
    metric: str = "auprc"
) -> list[float]:

    values = []

    for fold in FOLDS:
        file_path = model_dir / f"fold_{fold}" / "metrics.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        df = pd.read_csv(file_path)

        if len(df.columns) == 1:
            df = pd.read_csv(file_path, sep="\t")

        df.columns = df.columns.str.strip()
        df["class"] = df["class"].astype(str).str.strip()

        matching_rows = df[
            df["class"].str.lower() == class_name.strip().lower()
        ]

        if matching_rows.empty:
            raise ValueError(
                f"Class '{class_name}' was not found in {file_path}.\n"
                f"Available classes:\n{df['class'].tolist()}"
            )

        if metric not in df.columns:
            raise KeyError(
                f"Metric '{metric}' not found in {file_path}.\n"
                f"Available columns: {df.columns.tolist()}"
            )

        values.append(float(matching_rows.iloc[0][metric]))

    return values

def get_class_names(model_dir: Path) -> list[str]:
    file_path = model_dir / "fold_0" / "metrics.csv"

    df = pd.read_csv(file_path)

    if len(df.columns) == 1:
        df = pd.read_csv(file_path, sep="\t")

    return df["class"].astype(str).str.strip().tolist()

# def run_repeated_measures_anova(results_df: pd.DataFrame):
#     """
#     results_df:
#         rows = folds
#         columns = models
#     """
#
#     long_df = (
#         results_df
#         .reset_index(names="fold")
#         .melt(
#             id_vars="fold",
#             var_name="model",
#             value_name="score"
#         )
#     )
#
#     anova = AnovaRM(
#         long_df,
#         depvar="score",
#         subject="fold",
#         within=["model"]
#     ).fit()
#
#     print(anova)
#
#     p_value = anova.anova_table.loc["model", "Pr > F"]
#     f_value = anova.anova_table.loc["model", "F Value"]
#
#     return f_value, p_value



def run_pairwise_ttests(results_df, correction="holm"):

    rows = []

    for model_a, model_b in combinations(results_df.columns, 2):

        values_a = results_df[model_a].to_numpy()
        values_b = results_df[model_b].to_numpy()

        statistic, raw_p = ttest_rel(
            values_a,
            values_b
        )

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_a": values_a.mean(),
            "mean_b": values_b.mean(),
            "mean_difference": (values_a-values_b).mean(),
            "t_statistic": statistic,
            "raw_p": raw_p,
        })

    result_df = pd.DataFrame(rows)

    reject, corrected_p, _, _ = multipletests(
        result_df["raw_p"],
        method=correction
    )

    result_df["holm_corrected_p"] = corrected_p
    result_df["significant"] = reject

    return result_df.sort_values("holm_corrected_p")

def run_repeated_measures_anova(
    results_df: pd.DataFrame
) -> tuple[float, float]:
    """
    Run repeated-measures ANOVA.

    Parameters
    ----------
    results_df:
        Rows are folds and columns are models.

    Returns
    -------
    f_statistic, p_value
    """

    # AnovaRM requires the data in long format:
    # fold | model | score
    long_df = (
        results_df
        .copy()
        .reset_index()
        .rename(columns={"index": "fold"})
        .melt(
            id_vars="fold",
            var_name="model",
            value_name="score"
        )
    )

    anova_result = AnovaRM(
        data=long_df,
        depvar="score",
        subject="fold",
        within=["model"]
    ).fit()

    anova_table = anova_result.anova_table

    f_statistic = float(
        anova_table.loc["model", "F Value"]
    )
    p_value = float(
        anova_table.loc["model", "Pr > F"]
    )

    print("\nRepeated-measures ANOVA")
    print(f"F-statistic: {f_statistic:.4f}")
    print(f"p-value:     {p_value:.6f}")

    return f_statistic, p_value

def run_pairwise_paired_ttests(
    results_df: pd.DataFrame,
    correction: str = "holm"
) -> pd.DataFrame:
    """
    Run paired t-tests between every model pair.

    Holm correction is applied across all model comparisons
    contained in results_df.
    """

    rows = []

    for model_a, model_b in combinations(results_df.columns, 2):
        values_a = results_df[model_a].to_numpy(dtype=float)
        values_b = results_df[model_b].to_numpy(dtype=float)

        differences = values_a - values_b

        # Handle the case where both models have identical results
        if np.allclose(differences, 0):
            t_statistic = 0.0
            raw_p = 1.0
        else:
            t_statistic, raw_p = ttest_rel(
                values_a,
                values_b,
                alternative="two-sided"
            )

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_a": values_a.mean(),
            "std_a": values_a.std(ddof=1),
            "mean_b": values_b.mean(),
            "std_b": values_b.std(ddof=1),
            "mean_difference": differences.mean(),
            "std_difference": differences.std(ddof=1),
            "t_statistic": t_statistic,
            "raw_p": raw_p,
            "raw_significant": raw_p < 0.05,
        })

    result_df = pd.DataFrame(rows)

    reject, corrected_p, _, _ = multipletests(
        result_df["raw_p"],
        alpha=0.05,
        method=correction
    )

    result_df["holm_corrected_p"] = corrected_p
    result_df["significant_after_holm"] = reject

    return result_df.sort_values(
        ["holm_corrected_p", "raw_p"]
    ).reset_index(drop=True)

def read_weighted_auprc(model_dir: Path) -> list[float]:
    """
    Compute weighted AUPRC for each fold from metrics.csv.

    weighted AUPRC =
        sum(class_auprc * class_support) / sum(class_support)
    """

    values = []

    for fold in FOLDS:
        file_path = model_dir / f"fold_{fold}" / "metrics.csv"

        if not file_path.exists():
            raise FileNotFoundError(f"Missing file: {file_path}")

        df = pd.read_csv(file_path)

        # Handle tab-separated files
        if len(df.columns) == 1:
            df = pd.read_csv(file_path, sep="\t")

        df.columns = df.columns.str.strip()

        required_columns = ["auprc", "support"]
        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise KeyError(
                f"Missing columns {missing_columns} in {file_path}.\n"
                f"Available columns: {df.columns.tolist()}"
            )

        auprc = pd.to_numeric(df["auprc"], errors="coerce")
        support = pd.to_numeric(df["support"], errors="coerce")

        valid = auprc.notna() & support.notna()

        auprc = auprc[valid]
        support = support[valid]

        if support.sum() == 0:
            raise ValueError(
                f"Total support is zero in {file_path}"
            )

        weighted_auprc = np.average(
            auprc,
            weights=support
        )

        values.append(float(weighted_auprc))

    return values

# ----- use the statistical stuff:
# ============================================================
# WEIGHTED AUPRC
# ============================================================

weighted_auprc_results = {
    model_name: read_weighted_auprc(model_dir)
    for model_name, model_dir in MODEL_DIRS.items()
}

weighted_auprc_df = pd.DataFrame(
    weighted_auprc_results,
    index=[f"fold_{i}" for i in FOLDS]
)

print("\nWeighted AUPRC per fold:")
print(weighted_auprc_df)


# ------------------------------------------------------------
# Friedman test
# ------------------------------------------------------------

friedman_stat, friedman_p = run_friedman(
    weighted_auprc_df
)

if friedman_p < 0.05:
    print("At least one model differs significantly.")
else:
    print(
        "No statistically significant overall "
        "difference was detected."
    )


# ------------------------------------------------------------
# Pairwise Wilcoxon tests
# ------------------------------------------------------------

wilcoxon_results = run_pairwise_wilcoxon(
    weighted_auprc_df
)

print("\nWeighted-AUPRC pairwise Wilcoxon tests")
print(wilcoxon_results.to_string(index=False))


# ------------------------------------------------------------
# Save weighted AUPRC + Wilcoxon results
# ------------------------------------------------------------

weighted_auprc_df.to_csv(
    "/argusdata4/sarah.teitz/figures/statistics/"
    "weighted_auprc_per_fold.csv"
)

wilcoxon_results.to_csv(
    "/argusdata4/sarah.teitz/figures/statistics/"
    "weighted_auprc_wilcoxon_holm.csv",
    index=False
)


# ------------------------------------------------------------
# Repeated-measures ANOVA
# ------------------------------------------------------------

weighted_anova_f, weighted_anova_p = (
    run_repeated_measures_anova(
        weighted_auprc_df
    )
)

weighted_anova_df = pd.DataFrame([{
    "metric": "weighted_auprc",
    "number_of_models": weighted_auprc_df.shape[1],
    "number_of_folds": weighted_auprc_df.shape[0],
    "anova_f_statistic": weighted_anova_f,
    "anova_p": weighted_anova_p,
    "significant": weighted_anova_p < 0.05,
}])


# ------------------------------------------------------------
# Pairwise paired t-tests
# ------------------------------------------------------------

weighted_ttest_df = run_pairwise_paired_ttests(
    weighted_auprc_df,
    correction="holm"
)

weighted_ttest_df.insert(
    0,
    "metric",
    "weighted_auprc"
)


# ------------------------------------------------------------
# Save ANOVA + paired t-tests
# ------------------------------------------------------------

weighted_anova_df.to_csv(
    "/argusdata4/sarah.teitz/figures/statistics/"
    "weighted_auprc_anova.csv",
    index=False
)

weighted_ttest_df.to_csv(
    "/argusdata4/sarah.teitz/figures/statistics/"
    "weighted_auprc_paired_ttest_holm.csv",
    index=False
)


print("\nWeighted-AUPRC ANOVA")
print(weighted_anova_df.to_string(index=False))

print("\nWeighted-AUPRC paired t-tests")
print(weighted_ttest_df.to_string(index=False))

########## per class analysis: ###########
all_class_summary = []
all_class_wilcoxon_results = []

class_names = get_class_names(
    next(iter(MODEL_DIRS.values()))
)

# --- Pass 1: collect raw Friedman results for all classes ---
raw_friedman = []

for class_name in class_names:
    class_results = {
        model_name: read_class_metric(
            model_dir=model_dir,
            class_name=class_name,
            metric="auprc"
        )
        for model_name, model_dir in MODEL_DIRS.items()
    }

    class_df = pd.DataFrame(
        class_results,
        index=[f"fold_{i}" for i in FOLDS]
    )

    friedman_statistic, friedman_p = friedmanchisquare(
        *[
            class_df[model].to_numpy()
            for model in class_df.columns
        ]
    )

    raw_friedman.append({
        "class_name": class_name,
        "class_df": class_df,
        "friedman_statistic": friedman_statistic,
        "friedman_raw_p": friedman_p,
    })

# --- Apply Holm correction across all Friedman p-values ---
from statsmodels.stats.multitest import multipletests

raw_ps = [r["friedman_raw_p"] for r in raw_friedman]
_, holm_corrected_ps, _, _ = multipletests(raw_ps, method="holm")

# --- Pass 2: pairwise Wilcoxon + assemble summary ---
for r, friedman_holm_p in zip(raw_friedman, holm_corrected_ps):
    class_name = r["class_name"]
    class_df = r["class_df"]
    friedman_reject = friedman_holm_p < 0.05

    wilcoxon_df = run_pairwise_wilcoxon(class_df, correction="holm")
    wilcoxon_df.insert(0, "class", class_name)
    all_class_wilcoxon_results.append(wilcoxon_df)

    significant_pairs_df = wilcoxon_df[wilcoxon_df["significant"]]

    if significant_pairs_df.empty:
        significant_pairs = "None"
    else:
        significant_pairs = "; ".join(
            f"{row['model_a']} vs {row['model_b']} "
            f"(Holm p={row['holm_corrected_p']:.3f})"
            for _, row in significant_pairs_df.iterrows()
        )

    all_class_summary.append({
        "class": class_name,
        "friedman_statistic": r["friedman_statistic"],
        "friedman_raw_p": r["friedman_raw_p"],
        "friedman_holm_p": friedman_holm_p,
        "significant": friedman_reject,
        "significant_wilcoxon_pairs_after_holm": significant_pairs,
    })

# Create summary table
class_summary_df = pd.DataFrame(all_class_summary)

# Optional rounding for the thesis/reporting CSV
class_summary_df["friedman_statistic"] = (
    class_summary_df["friedman_statistic"].round(2)
)

class_summary_df["friedman_raw_p"] = (
    class_summary_df["friedman_raw_p"].round(3)
)

# Combine the complete pairwise results
all_class_wilcoxon_df = pd.concat(
    all_class_wilcoxon_results,
    ignore_index=True
)

# Concise thesis summary table
class_summary_df.to_csv(
    statistics_dir / "per_class_statistical_summary_friedman.csv",
    index=False
)


# Complete Wilcoxon table for supplementary details
all_class_wilcoxon_df.to_csv(
    statistics_dir / "per_class_wilcoxon_holm.csv",
    index=False
)


print("\nPer-class statistical summary:")
print(class_summary_df.to_string(index=False))


# ============================================================
# PER-CLASS AUPRC: REPEATED-MEASURES ANOVA + PAIRED T-TESTS
# ============================================================

from scipy.stats import ttest_rel
from statsmodels.stats.anova import AnovaRM


def run_repeated_measures_anova(
    results_df: pd.DataFrame
) -> tuple[float, float]:
    """
    Rows: folds
    Columns: models
    """

    long_df = (
        results_df
        .copy()
        .reset_index(names="fold")
        .melt(
            id_vars="fold",
            var_name="model",
            value_name="score"
        )
    )

    result = AnovaRM(
        data=long_df,
        depvar="score",
        subject="fold",
        within=["model"]
    ).fit()

    f_statistic = float(
        result.anova_table.loc["model", "F Value"]
    )
    p_value = float(
        result.anova_table.loc["model", "Pr > F"]
    )

    return f_statistic, p_value


def run_pairwise_paired_ttests(
    results_df: pd.DataFrame,
    correction: str = "holm"
) -> pd.DataFrame:

    rows = []

    for model_a, model_b in combinations(
        results_df.columns,
        2
    ):
        values_a = results_df[model_a].to_numpy(dtype=float)
        values_b = results_df[model_b].to_numpy(dtype=float)

        differences = values_a - values_b

        if np.allclose(differences, 0):
            t_statistic = 0.0
            raw_p = 1.0
        else:
            t_statistic, raw_p = ttest_rel(
                values_a,
                values_b,
                alternative="two-sided"
            )

        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_a": values_a.mean(),
            "std_a": values_a.std(ddof=1),
            "mean_b": values_b.mean(),
            "std_b": values_b.std(ddof=1),
            "mean_difference": differences.mean(),
            "std_difference": differences.std(ddof=1),
            "t_statistic": float(t_statistic),
            "raw_p": float(raw_p),
            "raw_significant": raw_p < 0.05,
        })

    result_df = pd.DataFrame(rows)

    reject, corrected_p, _, _ = multipletests(
        result_df["raw_p"],
        alpha=0.05,
        method=correction
    )

    result_df["holm_corrected_p"] = corrected_p
    result_df["significant_after_holm"] = reject

    return result_df.sort_values(
        ["holm_corrected_p", "raw_p"]
    ).reset_index(drop=True)


class_names = get_class_names(
    next(iter(MODEL_DIRS.values()))
)

all_class_anova_results = []
all_class_ttest_results = []

for class_name in class_names:

    # Read AUPRC for every model and fold
    class_results = {
        model_name: read_class_metric(
            model_dir=model_dir,
            class_name=class_name,
            metric="auprc"
        )
        for model_name, model_dir in MODEL_DIRS.items()
    }

    class_df = pd.DataFrame(
        class_results,
        index=[f"fold_{i}" for i in FOLDS]
    )

    # --------------------------------------------------------
    # Repeated-measures ANOVA
    # --------------------------------------------------------
    anova_f, anova_p = run_repeated_measures_anova(
        class_df
    )

    model_means = class_df.mean()
    model_stds = class_df.std(ddof=1)

    best_model = model_means.idxmax()

    all_class_anova_results.append({
        "class": class_name,
        "anova_f_statistic": anova_f,
        "anova_p": anova_p,
        "best_model": best_model,
        "best_mean_auprc": model_means[best_model],
        "best_std_auprc": model_stds[best_model],
        "significant_before_holm": anova_p < 0.05,
    })

    # --------------------------------------------------------
    # Pairwise paired t-tests
    # --------------------------------------------------------
    class_ttest_df = run_pairwise_paired_ttests(
        class_df,
        correction="holm"
    )

    class_ttest_df.insert(
        0,
        "class",
        class_name
    )

    all_class_ttest_results.append(
        class_ttest_df
    )


# ============================================================
# Save ANOVA results
# ============================================================

per_class_anova_df = pd.DataFrame(
    all_class_anova_results
)

# Holm correction across the class-level ANOVA tests
anova_reject, anova_corrected_p, _, _ = multipletests(
    per_class_anova_df["anova_p"],
    alpha=0.05,
    method="holm"
)

per_class_anova_df["holm_corrected_p"] = (
    anova_corrected_p
)

per_class_anova_df["significant_after_holm"] = (
    anova_reject
)

per_class_anova_df = per_class_anova_df.sort_values(
    "anova_p"
).reset_index(drop=True)

anova_output_path = (
    statistics_dir / "per_class_anova_results.csv"
)

per_class_anova_df.to_csv(
    anova_output_path,
    index=False
)


# ============================================================
# Save paired t-test results
# ============================================================

per_class_ttest_df = pd.concat(
    all_class_ttest_results,
    ignore_index=True
)

ttest_output_path = (
    statistics_dir /
    "per_class_paired_ttest_holm.csv"
)

per_class_ttest_df.to_csv(
    ttest_output_path,
    index=False
)


print("\nPer-class repeated-measures ANOVA:")
print(per_class_anova_df.to_string(index=False))

print("\nPer-class paired t-tests:")
print(per_class_ttest_df.to_string(index=False))

print(f"\nSaved ANOVA results to:\n{anova_output_path}")
print(f"\nSaved paired t-test results to:\n{ttest_output_path}")

##### weighted sampling weighted AUPRC:
weighted_sampling = read_weighted_auprc(Path('/argusdata4/sarah.teitz/classification/weight_samp_t12_0.0001_8_labeled/t1_t2_classification/'))
mean = np.mean(weighted_sampling)
std = np.std(weighted_sampling)

print("Mean:", mean)
print("STD:", std)
print('done')