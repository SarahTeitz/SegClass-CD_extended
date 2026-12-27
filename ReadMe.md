# SegClass-CD – Lab Repository

![Model Architecture](images/model.png)

# Overview

These files were used to train, evaluate and test the SegClass-CD model, used to classify T1 and T2 MRE images for eight ileal radiological findings:
Wall thickness, wall enhancement, inflammation, stenosis, pre-stenotic dilation, comb sign, fistula and mesenteric edema/fat stranding.

This is an extended, lab-specific version of the original SegClass-CD: https://github.com/SarahTeitz/SegClass-CD

# Repository structure:
1. train.py - to train the model using 5-fold-validation.
    To train single contrast model - model args should be 'GEM_multiple_classification', to train T1 single contrast model instead of T2, T1_only args should be True.
    To train multi contrast model, use model args 't1_t2_classification'. Extra model args are for ablation tests.
2. validation.py - part of 5-fold-validation.
3. test.py - to extract model metrics for each fold.
4. figures.py - produces bar plots.
5. metrics.py - produces metrics table.
6. statistical_annalysis.py - for Freidman test, ANOVA, Wilcoxon and t-tests.
7. Atten_viz.py - produces T1 and T2 images with an overlay of the segmentation mask and attribution mask.
   
# Requirements and Installation
The required Python packages and dependencies are listed in requirements.txt.

To install the dependencies:
```bash
pip install -r requirements.txt
```

# Usage
Training:
The training script supports single-contrast and multi-contrast classification.

Single-contrast model:
```bash
python train.py --model GEM_multiple_classification
```

To train using T1 instead of T2, set T1_only=True in the model arguments.

Multi-contrast model:
```bash
python train.py --model t1_t2_classification
```

Additional model arguments can be used for ablation experiments.

Test:
similar to training



