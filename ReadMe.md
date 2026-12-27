# SegClass-CD – Lab Repository

![Model Architecture](images/model.png)

These files were used to train, evaluate and test the SegClass-CD model, used to classify T1 and T2 MRE images for eight ileal radiological findings. 
For more information, see my thesis on Segmentation-Guided Multi-Label Classification of Ileal Crohn's Disease Findings on Multi-Contrast MR Enterography.
You may also check my repo for SegClass-CD: https://github.com/SarahTeitz/SegClass-CD

Documents and what they do:
1. train.py - to train the model using 5-fold-validation.
    To train single contrast model - model args should be 'GEM_multiple_classification', to train T1 single contrast model instead of T2, T1_only args should be True.
    To train multi contrast model, use model args 't1_t2_classification'. Extra model args are for ablation tests.
2. validation.py - part of 5-fold-validation.
3. test.py - to extract model metrics for each fold.
4. figures.py - produces bar plots.
5. metrics.py - produces metrics table.
6. statistical_annalysis.py - for Freidman test, ANOVA, Wilcoxon and t-tests.
7. Atten_viz.py - produces T1 and T2 images with an overlay of the segmentation mask and attribution mask.



