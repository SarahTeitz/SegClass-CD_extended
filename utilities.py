# how to get my data into a dataloader:

# imports:
import SimpleITK as sitk
from pathlib import Path
import math
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchio as tio
from torch.utils.data import Dataset
from scipy.ndimage import binary_dilation
import os, random
import warnings



# # on the fly image resampling:
# def segmentation_resampling(moving_seg, new_spacing):
#     moving_seg = moving_seg
#     original_spacing = moving_seg.GetSpacing()
#     original_size = moving_seg.GetSize()
#     new_size = [int(np.round(original_size[i] * (original_spacing[i] / new_spacing[i]))) for i in range(3)]
#     resampler = sitk.ResampleImageFilter()
#     resampler.SetSize(new_size)
#     resampler.SetOutputSpacing(new_spacing)
#     resampler.SetOutputOrigin(moving_seg.GetOrigin())  # Keep the original origin
#     resampler.SetOutputDirection(moving_seg.GetDirection())  # Keep the original direction
#     resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # Use NN interpolation for image data
#     resampler.SetDefaultPixelValue(0)  # Value for areas outside the original image
#     # Resample the image
#     resampled_seg = resampler.Execute(moving_seg)
#     return resampled_seg
#
# def image_resampling(moving_img, new_spacing):
#     moving_image = moving_img
#     original_spacing = moving_image.GetSpacing()
#     original_size = moving_image.GetSize()
#     new_size = [int(np.round(original_size[i] * (original_spacing[i] / new_spacing[i]))) for i in range(3)]
#     # Create the resample filter
#     resampler = sitk.ResampleImageFilter()
#     resampler.SetSize(new_size)
#     resampler.SetOutputSpacing(new_spacing)
#     resampler.SetOutputOrigin(moving_image.GetOrigin())  # Keep the original origin
#     resampler.SetOutputDirection(moving_image.GetDirection())  # Keep the original direction
#     resampler.SetInterpolator(sitk.sitkLinear)  # Use linear interpolation for image data
#     resampler.SetDefaultPixelValue(0)  # Value for areas outside the original image
#     # Resample the image
#     resampled_image = resampler.Execute(moving_image)
#     return resampled_image

def img_tranformations(spacing, label_map, dilation, if_add_t1): #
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
    tio.CropOrPad(target_shape=None, mask_name='t2_seg'),

    # # 1) Random flips on each axis
    # tio.RandomFlip(axes=('LR','AP','IS'), flip_probability=0.5),
    #
    # # 2) Random affine = rotations + scaling in one shot
    # tio.RandomAffine(
    #     scales=(0.7, 1.4),              # scale range
    #     degrees=30,                     # ±30° around each axis
    #     translation=0,                  # no random translation
    #     isotropic=False,
    #     image_interpolation='linear'
    # ),
    # #
    # # 3) Elastic deformation
    # tio.RandomElasticDeformation(
    #     num_control_points=(5, 5, 5),           # similar to nnU-Net’s grid
    #     max_displacement=(3, 3, 3),  # decrease
    #     locked_borders=2,
    #     p=0.3,
    #     image_interpolation='linear'
    # ),
    #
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

# class MRISegDataset(Dataset):
#     def __init__(self, ids, labels, img_dir, seg_dir, img_shape):
#         self.ids       = ids
#         self.labels    = labels
#         self.img_dir   = Path(img_dir)
#         self.seg_dir   = Path(seg_dir)
#         self.transforms = img_tranformations()
#         self.img_shape = img_shape
#
#     def __len__(self):
#         return len(self.ids)
#
#     def __getitem__(self, i):
#         pid = self.ids[i]
#         short_id = pid[1:]
#         # load MRI + segmentation (assumes .nii or .nii.gz)
#         # img_nii = sitk.ReadImage(self.img_dir/f"{pid}.nii.gz")
#         # 1) find the image
#         img_folder = self.seg_dir / short_id
#         img_files = sorted(img_folder.glob("*.nii*"))
#         print(len(img_files), short_id)
#         if len(img_files) == 0:
#             print(f"[WARNING] No image for PID={pid!r} in {img_folder}")
#             return None
#
#         img_nii = sitk.ReadImage(img_files[0])
#         seg_path = next((self.seg_dir / short_id/"seg").glob("*.nii*"))
#         seg_nii = sitk.ReadImage(seg_path)
#
#         #resampeling images:
#         resamp_img = image_resampling(img_nii, self.img_shape)
#         resamp_seg = segmentation_resampling(seg_nii, self.img_shape)
#
#         #convert to numpy:
#         img = sitk.GetArrayFromImage(resamp_img).astype(np.float32)   # shape (D,H,W)
#         seg = sitk.GetArrayFromImage(resamp_seg).astype(np.float32)   # same shape
#
#         # stack into two‐channel input: (2, D, H, W)
#         x = np.stack([img, seg], axis=0)
#
#         y = self.labels[i]  # shape (C,)
#
#         if self.transforms:
#             x = self.transforms(x)  # e.g. TorchIO, albumentations, etc.
#
#         return torch.from_numpy(x), torch.from_numpy(y)

def make_subjects(ids, labels, dir, T1_dir, if_add_t1 = False, if_T1_only = False):
    """
    Build a list of tio.Subjects from your ID/label lists.
    """
    subjects = []
    root = Path(dir)
    t1_root = Path(T1_dir)

    ids = np.atleast_1d(ids).tolist()
    labels = np.atleast_1d(labels).tolist()

    for pid, label in zip(ids, labels):
        short = str(pid[1:])  # drop the leading 'S'

        # 1) find image file
        img_folder = root / short
        img_files  = sorted(img_folder.glob('*.nii*'))
        if not img_files:
            print(f"[WARN] No image for {pid} in {img_folder}")
            continue
        img_path = str(img_files[0])

        # 2) find seg file
        seg_folder = root / short / 'seg'
        seg_files  = sorted(seg_folder.glob('*.nii*'))
        if not seg_files:
            print(f"[WARN] No seg for {pid} in {seg_folder}")
            continue
        seg_path = str(seg_files[0])

        # find T1 image file:
        if if_add_t1 or if_T1_only:
            T1_folder = t1_root/short
            t1_files = list(T1_folder.rglob("2.nii.gz"))
            if not t1_files: # if there isn't any 2.nii.gz file
                t1_files = list(T1_folder.rglob("0.nii.gz"))
            # print(short)
            t1_path = str(t1_files[0])

        # 3) build a Subject
        if if_add_t1:
            subject = tio.Subject(
                t2 = tio.ScalarImage(img_path),
                t2_seg = tio.LabelMap(seg_path),
                class_label = torch.tensor(label),
                ids = pid,
                t1 = tio.ScalarImage(t1_path),
            )
        elif if_T1_only:
            subject = tio.Subject(
                t2=tio.ScalarImage(t1_path),  # going to train just like T2 images
                t2_seg=tio.LabelMap(seg_path),
                class_label=torch.tensor(label),
                ids=pid,
            )
        else:
            subject = tio.Subject(
                t2=tio.ScalarImage(img_path),
                t2_seg=tio.LabelMap(seg_path),
                class_label=torch.tensor(label),
                ids=pid,
            )

        subjects.append(subject)
    return subjects


def plot_and_save_losses(train_losses, valid_losses=None, out_path="loss_curve.png"):
    """
    Plots training (and optional validation) loss curves and writes to `out_path`.
    """
    plt.figure(figsize=(6,4))
    plt.plot(train_losses, label="Train Loss")
    if valid_losses is not None:
        epoch_axis = np.arange(0,len(train_losses), len(train_losses)/len(valid_losses))
        plt.plot(epoch_axis, valid_losses, label="Valid Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# def skip_none_collate(batch):
#     # batch is a list of [img, seg, label] or None
#     batch = [b for b in batch if b is not None]
#     if not batch:
#         return None  # or raise if you really can’t proceed
#     return default_collate(batch)


# def crop_or_pad_collate(batch):
#     # Find the maximum spatial shape in the batch (D, H, W)
#     spatial_shapes = [subject['t2'].shape[1:] for subject in batch]
#     max_shape = tuple(max(sizes) for sizes in zip(*spatial_shapes))
#
#     D_max = max_shape[0]
#     H_max = max_shape[1]
#     W_max = max_shape[2]
#
#     def roundup(v, d=128):return math.ceil(v / d) * d
#
#     H_new = roundup(H_max, 128)
#     W_new = roundup(W_max, 128)
#
#     # Apply CropOrPad to each subject to match max_shape
#     transform = tio.CropOrPad(target_shape= (D_max, H_new, W_new))
#
#     padded_batch = []
#     for subject in batch:
#         padded_subject = transform(subject)
#         padded_batch.append(padded_subject)
#
#     # Stack the tensors into a batch
#     batch_dict = {}
#     for key in padded_batch[0].keys():
#         batch_dict[key] = torch.stack([s[key].data for s in padded_batch])
#
#     return batch_dict


class ResampleToSpacingWithSegMatch(tio.Transform):
    def __init__(self, spacing=(1.0, 1.0, 1.0), image_keys=('t2'), seg_key='t2_seg', seg_match_image_key='t2'):
        super().__init__()
        if isinstance(image_keys, (str, bytes)):
            image_keys = [image_keys]
        self.spacing = spacing
        self.image_keys = list(image_keys)
        self.seg_key = seg_key
        self.seg_match_image_key = seg_match_image_key or (self.image_keys[0] if len(self.image_keys) > 0 else None)

    def apply_transform(self, subject):
        # Resample the T2 image:
        ref_img = subject[self.seg_match_image_key]
        ref_img_res = tio.Resample(self.spacing)(ref_img)
        subject[self.seg_match_image_key] = ref_img_res
        # Resample other images like T1:
        for key in self.image_keys:
            if key not in subject:
                warnings.warn(f"Image key '{key}' not found in subject — skipping.")
                continue
            if key == self.seg_match_image_key:
                continue
            subject[key] = tio.Resample(target=ref_img_res)(subject[key])

        # Resample the segmentation to match the image
        segmentation = subject[self.seg_key]
        target_image = subject[self.seg_match_image_key]
        resampled_seg = tio.Resample(target=target_image, label_interpolation='nearest')(segmentation)
        if resampled_seg.shape[1:] != target_image.shape[1:]:  # [C, H, W, D]
            # Fallback to resize to match image shape
            resized_seg = tio.Resize(target_image.shape[1:], label_interpolation='nearest')(resampled_seg)
            # Force integer labels
            resized_seg_fixed = resized_seg.data.round().clamp_min(0).long()
            # seg.set_data(seg.data.round().clamp_min(0).long())
            subject[self.seg_key] = resized_seg_fixed
            # subject[self.seg_key] = resized_seg
        else:
            subject[self.seg_key] = resampled_seg

        return subject

# class CropMask128(tio.Transform):
#     def __init__(self, image_key='t2', seg_key='t2_seg'):
#         super().__init__()
#         self.image_key = image_key
#         self.seg_key = seg_key
#
#     def apply_transform(self, subject):
#         segmentation = subject[self.seg_key]
#         seg_tensor = segmentation.data  # shape [1, D, H, W]
#         mask_3d = seg_tensor.squeeze(0) > 0  # shape [D, H, W]
#
#         # 1) tight mask bbox
#         coords = torch.nonzero(mask_3d, as_tuple=False)
#         if coords.numel() == 0:
#             # no foreground at all → skip cropping & just return the original subject
#             return subject
#         z0, y0, x0 = coords.min(0)[0].tolist()
#         z1, y1, x1 = coords.max(0)[0].tolist()
#
#         # 2) compute original sizes
#         D = z1 - z0 + 1
#         H = y1 - y0 + 1
#         W = x1 - x0 + 1
#
#         # 3) roundup H,W to next multiple of 128
#         def roundup(v, d=128): return math.ceil(v / d) * d
#
#         H_t = roundup(H)
#         W_t = roundup(W)
#         D_t = D  # you said keep Z tight
#
#         # 4) compute how much to expand on each side
#         dh = H_t - H
#         dw = W_t - W
#         dh0, dh1 = dh // 2, dh - dh // 2
#         dw0, dw1 = dw // 2, dw - dw // 2
#
#         # 5) new crop coords clamped to image
#         D0, H0, W0 = subject.spatial_shape  # TorchIO stores (D, H, W)
#         z0n, z1n = z0, z1  # no change in Z
#         y0n = max(y0 - dh0, 0)
#         y1n = min(y1 + dh1, H0)
#         x0n = max(x0 - dw0, 0)
#         x1n = min(x1 + dw1, W0)
#
#         # 6) crop box in TorchIO order is (z0,z1, y0,y1, x0,x1)
#         subject = tio.Crop((z0n, z1n, y0n, y1n, x0n, x1n))(subject)
#         return subject

# def CropToMask128(subject: tio.Subject) -> tio.Subject:
#     seg_img = subject['t2_seg']
#     seg_tensor = seg_img.data #shape [1, D, H, W]
#     mask_3d = seg_tensor.squeeze(0) > 0 #shape [D, H, W]
#
#     # 1) tight mask bbox
#     coords = torch.nonzero(mask_3d, as_tuple=False)
#     z0, y0, x0 = coords.min(0)[0].tolist()
#     z1, y1, x1 = coords.max(0)[0].tolist()
#
#     # 2) compute original sizes
#     D = z1 - z0 + 1
#     H = y1 - y0 + 1
#     W = x1 - x0 + 1
#
#     # 3) roundup H,W to next multiple of 128
#     def roundup(v, d=128): return math.ceil(v / d) * d
#     H_t = roundup(H)
#     W_t = roundup(W)
#     D_t = D  # you said keep Z tight
#
#     # 4) compute how much to expand on each side
#     dh = H_t - H
#     dw = W_t - W
#     dh0, dh1 = dh//2, dh - dh//2
#     dw0, dw1 = dw//2, dw - dw//2
#
#     # 5) new crop coords clamped to image
#     _, _, D0, H0, W0 = subject.spatial_shape  # TorchIO stores (C, D, H, W)
#     z0n, z1n = z0, z1  # no change in Z
#     y0n = max(y0 - dh0, 0)
#     y1n = min(y1 + dh1, H0)
#     x0n = max(x0 - dw0, 0)
#     x1n = min(x1 + dw1, W0)
#
#     # 6) crop box in TorchIO order is (z0,z1, y0,y1, x0,x1)
#     subject = tio.Crop((z0n, z1n, y0n, y1n, x0n, x1n))(subject)
#     return subject

class MultiLabelDilation(tio.Transform):
    def __init__(self, iterations=1, include_background=False):
        super().__init__()
        self.iterations = iterations
        self.include_background = include_background

    def apply_transform(self, subject):
        for name, image in subject.get_images_dict().items():
            if isinstance(image, tio.LabelMap):
                data = image.data.clone()
                # print((data>0).sum().item())
                dilated = torch.zeros_like(data)

                labels = torch.unique(data)
                # print(labels)
                if not self.include_background:
                    labels = labels[labels != 0]

                for lbl in labels:
                    mask = (data == lbl).cpu().numpy()
                    mask_dilated = binary_dilation(mask, iterations=self.iterations)
                    # dilated[0][torch.from_numpy(mask_dilated)] = lbl
                    add_region = mask_dilated & (dilated.cpu().numpy() == 0)
                    dilated[torch.from_numpy(add_region)] = int(lbl.item())
                image.set_data(dilated)
        return subject

# class MultiLabelDilation(tio.Transform):
#     def __init__(self, iterations=1, include_background=False, seg_keys=None):
#         super().__init__()
#         self.iterations = iterations
#         self.include_background = include_background
#         # If None, will apply to all LabelMaps
#         self.seg_keys = seg_keys
#
#     def apply_transform(self, subject):
#         # Build a new dictionary for the new subject
#         new_subject_dict = {}
#
#         for key, item in subject.items():
#             # Only apply dilation to LabelMaps in seg_keys (or all LabelMaps if seg_keys is None)
#             if isinstance(item, tio.LabelMap) and (self.seg_keys is None or key in self.seg_keys):
#                 data = item.data.clone()  # [H,W,D] or [1,H,W,D]
#                 dilated = data.clone()
#
#                 labels = torch.unique(data)
#                 if not self.include_background:
#                     labels = labels[labels != 0]
#
#                 has_channel = data.ndim == 4
#
#                 for lbl in labels:
#                     mask = (data == lbl).cpu().numpy()
#                     mask_dilated = binary_dilation(mask, iterations=self.iterations)
#
#                     add_region = mask_dilated & (dilated.cpu().numpy() == 0)
#                     dilated[torch.from_numpy(add_region)] = int(lbl.item())
#
#                 # Store the dilated segmentation
#                 new_subject_dict[key] = tio.LabelMap(tensor=dilated, affine=item.affine)
#
#             else:
#                 # Keep everything else unchanged (ScalarImage or torch.Tensor)
#                 new_subject_dict[key] = item
#
#         return tio.Subject(new_subject_dict)

def pad_to_batch_max_collate(batch, ref_key='t2', multiples=(128, 128, 16)):
    """
    Pad/crop each Subject in the batch to:
      H -> next multiple of multiples[0]
      W -> next multiple of multiples[1]
      D -> next multiple of multiples[2]
    Then stack into a plain dict of tensors.
    """
    Hy, Wx, Dz = multiples

    # 1) current shapes from the reference image in each Subject
    shapes = [sub[ref_key].spatial_shape for sub in batch]  # each (D,H,W)
    # print(shapes)
    H_max = max(s[0] for s in shapes)
    W_max = max(s[1] for s in shapes)
    D_max = max(s[2] for s in shapes)

    roundup = lambda v, m: int(math.ceil(v / m) * m)
    H_t = roundup(H_max, Hy)
    W_t = roundup(W_max, Wx)
    D_t = roundup(D_max, Dz)
    # print(H_t,W_t,D_t)

    # 2) harmonize shapes for ALL image keys in each Subject
    crop_pad = tio.CropOrPad((H_t, W_t, D_t))
    padded = [crop_pad(sub) for sub in batch]

    # 3) sanity-check shapes after padding (helps catch surprises fast)
    for i, sub in enumerate(padded):
        for k, v in sub.items():
            if isinstance(v, tio.Image):
                assert v.spatial_shape == (H_t, W_t, D_t), \
                    f"{k} item {i} has {v.spatial_shape}, expected {(H_t,W_t,D_t)}"

    # 4) build batch dict (images -> [B,C,D,H,W], labels -> stacked, metadata -> list)
    out = {}
    for k in padded[0].keys():
        v0 = padded[0][k]
        if isinstance(v0, tio.Image):
            out[k] = torch.stack([sub[k].data for sub in padded], dim=0)
        elif torch.is_tensor(v0):
            out[k] = torch.stack([sub[k] for sub in padded], dim=0)
        else:
            out[k] = [sub[k] for sub in padded]
    return out

# def check_max_shape(train_data):
#     max_shape = [0, 0, 0]
#     big_i = []
#     for i in range(len(train_data)):
#         subject = train_data[i]  # this applies the transforms
#         img = subject.t2.data[0]  # take channel 0, shape is [X, Y, Z]
#
#         for j, dim in enumerate(img.shape):
#             if dim > max_shape[j]:
#                 max_shape[j] = dim
#                 big_i.append(i)
#
#     print("Largest shape in dataset:", max_shape, "bigist i:", big_i)

class ChangeLabels(tio.Transform):
    """TorchIO transform to change labels in a LabelMap only."""

    def __init__(self, label_map, inplace=False):
        """
        Args:
            label_map (dict): mapping {old_label: new_label}, e.g., {2:0, 3:1}.
            inplace (bool): whether to modify the segmentation tensor in place.
        """
        super().__init__()
        self.label_map = label_map
        self.inplace = inplace

    def apply_transform(self, subject):
        # Only modify the 'seg' LabelMap
        if 't2_seg' not in subject:
            raise ValueError("Subject has no 'seg' key.")

        seg_tensor = subject['t2_seg'].data
        if not self.inplace:
            seg_tensor = seg_tensor.clone()

        for old_label, new_label in self.label_map.items():
            seg_tensor[seg_tensor == old_label] = new_label

        # subject.t2_seg.set_data(seg_tensor)
        subject['t2_seg'].set_data(seg_tensor)
        return subject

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

def test_tranformations(spacing, label_map, dilation, if_add_t1): #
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
    tio.CropOrPad(target_shape=None, mask_name='t2_seg'),

    # 7) Z-score normalization
    tio.ZNormalization(),
    ])
    return tranformations

def DINOv3_transformations(spacing, label_map):
    transformations = tio.Compose([
        # resample:
        ResampleToSpacingWithSegMatch(spacing=spacing, image_key='t2', seg_key='t2_seg'),

        # remove extra labels:
        ChangeLabels(label_map),

        MultiLabelDilation(iterations=2, include_background=False),

        # crop out the background:
        tio.CropOrPad(target_shape=None, mask_name='t2_seg'),

        # 7) Z-score normalization
        tio.ZNormalization(),
    ])
    return transformations

def seed_all(seed=42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except Exception:
        pass

def seed_worker(_):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed); random.seed(worker_seed)


def grad_report(model, top_k=15):
    stats = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        gn = g.norm(p=2).item()
        pn = p.detach().norm(p=2).item()
        ratio = gn / (pn + 1e-12)
        stats.append((name, gn, ratio))
    # sort by "depth": earlier layers usually appear earlier in names
    stats.sort(key=lambda t: t[0])
    print(f"{'layer':50s}  {'|grad|':>10s}  {'|grad|/|w|':>12s}")
    for name, gn, ratio in stats[:top_k]:
        print(f"{name:50s}  {gn:10.2e}  {ratio:12.2e}")
    return stats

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

def make_optimizer(model_name, lr, model):
    if 'MAE' in model_name:
        param_groups = [
            {"params": model.MAE_encoder.parameters(), "lr": 1*lr},
            {"params": model.encoder_class_head.parameters(), "lr": lr},
        ]
    elif 't1_t2_classification' in model_name:
        param_groups = [
            {"params": model.nnunet_feature_maps1.parameters(), "lr": 0.1*lr},
            {"params": model.nnunet_feature_maps2.parameters(), "lr": lr},
            {"params": model.GEM_head.parameters(), "lr": lr}
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": lr}]

    optimizer = torch.optim.AdamW(param_groups)
    return optimizer

def label_weights(train_labels):
    Y = np.asarray(train_labels)  # shape (N, L), multi-hot (0/1)
    Y = (Y > 0).astype(np.float64)
    # prevalence of each label in this TRAIN fold
    pos_counts = Y.sum(axis=0)  # shape (L,)
    N = Y.shape[0]
    # avoid div-by-zero for labels that don't appear in this fold
    pos_counts = np.clip(pos_counts, 1.0, None)
    # inverse prevalence (rarer label => larger weight)
    label_weights = N / pos_counts  # shape (L,)
    # subject weight = sum of weights of its positive labels
    sample_weights = (Y * label_weights).sum(axis=1)  # shape (N,)
    # if a subject has no positive labels, give it a small floor weight
    sample_weights = np.where(sample_weights > 0, sample_weights, sample_weights.mean() * 0.1)
    return sample_weights