import pandas as pd
import numpy as np

def parse_mean_sd(x):
    mean, sd = str(x).split("±")
    return float(mean.strip()), float(sd.strip())

def weighted_mean_sd(means, sds, weights):
    weights = np.asarray(weights)
    means = np.asarray(means)
    sds = np.asarray(sds)

    w = weights / weights.sum()

    mean = np.sum(w * means)
    sd = np.sqrt(np.sum((w**2) * (sds**2)))

    return mean, sd

def macro_mean_sd(means, sds):
    means = np.asarray(means)
    sds = np.asarray(sds)

    mean = means.mean()

    sd = np.sqrt(np.sum(sds**2)) / len(sds)

    return mean, sd

def summarize_multilabel_csv(csv_path):
    df = pd.read_csv(csv_path)

    support_mean = df["support"].apply(lambda x: parse_mean_sd(x)[0])

    ppv_mean, ppv_sd = zip(*df["precision(PPV)"].apply(parse_mean_sd))
    kappa_mean, kappa_sd = zip(*df["cohen_kappa"].apply(parse_mean_sd))
    auprc_mean, auprc_sd = zip(*df["auprc"].apply(parse_mean_sd))

    macro_auprc = macro_mean_sd(auprc_mean, auprc_sd)

    weighted_auprc = weighted_mean_sd(
        auprc_mean, auprc_sd, support_mean
    )

    weighted_ppv = weighted_mean_sd(
        ppv_mean, ppv_sd, support_mean
    )

    weighted_kappa = weighted_mean_sd(
        kappa_mean, kappa_sd, support_mean
    )

    return pd.Series({
        "Macro AUPRC":
            f"{macro_auprc[0]:.3f} ± {macro_auprc[1]:.3f}",

        "Weighted AUPRC":
            f"{weighted_auprc[0]:.3f} ± {weighted_auprc[1]:.3f}",

        "Weighted PPV":
            f"{weighted_ppv[0]:.3f} ± {weighted_ppv[1]:.3f}",

        "Weighted κ":
            f"{weighted_kappa[0]:.3f} ± {weighted_kappa[1]:.3f}"
    })

files = {
    "No modality weighting": "/argusdata4/sarah.teitz/classification/no_modality_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv",
    "Linear weighting": "/argusdata4/sarah.teitz/classification/linear_perclass_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv",
    "Learned weighting": "/argusdata4/sarah.teitz/classification/perclass_learnedmod_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv",
    "Attention weighting": "/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv",
    # "feature weighting": "/argusdata4/sarah.teitz/classification/feature_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv"
}

all_results = pd.DataFrame({
    model: summarize_multilabel_csv(path)
    for model, path in files.items()
}).T

print(all_results.round(3))

# Save
all_results.to_csv("/argusdata4/sarah.teitz/figures/model_modality_summary.csv", encoding="utf-8-sig",index=True)

print(all_results)

# ------------------------------------
