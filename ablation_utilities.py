# imports:
import SimpleITK as sitk
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset
from scipy.ndimage import binary_dilation
import os, random
import warnings
import torch.nn.functional as F
from utilities import ResampleToSpacingWithSegMatch, ChangeLabels, MultiLabelDilation


def ViT_tranformations(spacing, label_map, dilation, if_add_t1): #
    VIT_IMG_SIZE = (448, 368, 30)#(400, 400, 48)
    if if_add_t1:
        image_keys = ('t2', 't1')
    else:
        image_keys = ('t2')

    tranformations = tio.Compose([
    # resample:

    ResampleToSpacingWithSegMatch(spacing=spacing, image_keys=image_keys, seg_key='t2_seg'),

    # remove extra labels:
    ChangeLabels(label_map),

    MultiLabelDilation(iterations=dilation, include_background=False),

    # crop out the background:
    tio.CropOrPad(target_shape=VIT_IMG_SIZE,mask_name='t2_seg'),

    # 4) Random gamma contrast (approx nnU-Net’s gamma)
    tio.RandomGamma(log_gamma=(-0.3, 0.3)),

    # 5) Add Gaussian noise
    tio.RandomNoise(mean=0.0, std=(0, 0.1), p=0.15),

    # 6) (Optionally) Bias field
    tio.RandomBiasField(coefficients=0.3),

    # 7) Z-score normalization
    tio.ZNormalization(),
    ])
    return tranformations


def ViT_val_tranformations(spacing, label_map, dilation, if_add_t1): #
    VIT_IMG_SIZE = (448, 368, 30)#(400, 400, 48)
    if if_add_t1:
        image_keys = ('t2', 't1')
    else:
        image_keys = ('t2')

    tranformations = tio.Compose([
    # resample:

    ResampleToSpacingWithSegMatch(spacing=spacing, image_keys=image_keys, seg_key='t2_seg'),

    # remove extra labels:
    ChangeLabels(label_map),

    MultiLabelDilation(iterations=dilation, include_background=False),

    # crop out the background:
    tio.CropOrPad(target_shape=VIT_IMG_SIZE,mask_name='t2_seg'),

    # 7) Z-score normalization
    tio.ZNormalization(),
    ])
    return tranformations

class PercentileRescale(tio.IntensityTransform):
    """
    TorchIO version of MONAI's ScaleIntensityRangePercentilesd.

    For each selected image:
        - compute lower/upper intensity percentiles
        - map them to [out_min, out_max]
        - optionally clip outside values
    """

    def __init__(
        self,
        lower: float = 1.0,
        upper: float = 99.0,
        out_min: float = 0.0,
        out_max: float = 1.0,
        clip: bool = True,
        include: tuple = ('t2',),  # subject keys to apply to
        p: float = 1.0,
    ):
        super().__init__(p=p)
        assert 0 <= lower < upper <= 100, "lower and upper must be in [0, 100] and lower < upper"
        self.lower = lower
        self.upper = upper
        self.out_min = out_min
        self.out_max = out_max
        self.clip = clip
        self.include = include  # e.g. ('image',) or ('image', 'another_modality')

    def apply_transform(self, subject: tio.Subject) -> tio.Subject:

        image = subject['t2']
        data = image.data.float()  # (C, X, Y, Z)

        # Flatten spatial dims: (C, N)
        flat = data.reshape(data.shape[0], -1)

        # Compute per-channel percentiles
        q_low = torch.quantile(flat, self.lower / 100.0, dim=1, keepdim=True)
        q_high = torch.quantile(flat, self.upper / 100.0, dim=1, keepdim=True)

        # Avoid division by zero
        scale = (q_high - q_low).clamp_min(1e-6)

        # Rescale to [0, 1] first
        flat_norm = (flat - q_low) / scale

        # Map to [out_min, out_max]
        flat_scaled = flat_norm * (self.out_max - self.out_min) + self.out_min

        if self.clip:
            flat_scaled = flat_scaled.clamp(self.out_min, self.out_max)

        # Reshape back to original shape and update image data
        image.set_data(flat_scaled.view_as(data))

        return subject

def MAE_tranformations(spacing, label_map, dilation): #
    tranformations = tio.Compose([
    # resample:
    ResampleToSpacingWithSegMatch(spacing=spacing, image_keys='t2', seg_key='t2_seg'),

    # remove extra labels:
    ChangeLabels(label_map),

    MultiLabelDilation(iterations=dilation, include_background=False),

    # crop out the background:
    tio.CropOrPad(target_shape=(448, 368, 30), mask_name='t2_seg'),

    # scale intensities:
    PercentileRescale(),
    ])
    return tranformations

