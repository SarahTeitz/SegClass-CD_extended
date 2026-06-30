# purpose: to  dump functions that I don't use and don't want to erase (incase needed later)

# imports:
from transformers import AutoImageProcessor, AutoModel
# from argusdata4.amity.Dev.AY_MAE.models.py import MaskedAutoencoderViT_3D_Adapted as MAE3D
import SimpleITK as sitk
from pathlib import Path
import math
import torchio as tio
from torch.utils.data import Dataset
from scipy.ndimage import distance_transform_edt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from GeM_Classifier import multiple_featuremaps_GEM_classification, t1_t2_GEM_head
from feature_extractor import  nnUnet_feature_maps_multiple
from scipy.ndimage import distance_transform_edt
import numpy as np

################## feature extractor #################################
class nnUnet_feature_maps(nn.Module):
    '''
    purpose: to extract the feature maps right before the 1x1x1 convolution in nnUNet. the second to last section of the
    decoder should give 32 feature maps in the size of the original output
    '''

    def __init__(self,model_path="path_to_pretrained_nnunet", frozen_decoder = True):
        super().__init__()
        self.encoder_decoder = get_pretrained_nnunet(model_path, frozen_decoder)

    def forward(self, image):

        hook_handle = self.encoder_decoder.decoder.stages[-1].register_forward_hook(hook_)
        _ = self.encoder_decoder(image)
        feature_maps = self.encoder_decoder.decoder.stages[-1].post
        hook_handle.remove()
        return feature_maps

class DINOv3VolumeFeatureExtractor(nn.Module):
    """
    Frozen DINOv3 feature extractor for 3D volumes (axial slicing).

    Input:  x  [B, C_in, H, W, D]  (C_in=1 or 3 recommended)
    Output: fmap [B, C_out, H, W, D]  (C_out = hidden_size or out_dim)

    Notes:
    - Expects input intensities roughly in [0,1]. Set intensity_norm='minmax' to auto-scale.
    - If C_in=1 (grayscale), channels are tiled to 3 for DINOv3.
    - Processes all slices as a big 2D batch for speed (B*D).
    """
    def __init__(
        self,
        ckpt= 'checkpoint for DINOv3 model',
        out_dim: int | None = 128,         # set None to keep full hidden size
        intensity_norm: str = "minmax",    # 'none' or 'minmax' (per-volume)
        device: str | None = None,
    ):
        super().__init__()

        # Preprocessing config (for mean/std); disable resize/crop
        # print(ckpt)
        proc = AutoImageProcessor.from_pretrained(ckpt)
        proc.do_resize = False
        proc.do_center_crop = False
        # calculate mean and std for images:
        self.register_buffer("mean", torch.tensor(proc.image_mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std",  torch.tensor(proc.image_std).view(1, 3, 1, 1), persistent=False)

        # Frozen encoder
        self.enc = AutoModel.from_pretrained(ckpt)
        for p in self.enc.parameters():
            p.requires_grad = False
        self.enc.eval()

        self.ps = self.enc.config.patch_size
        self.R  = getattr(self.enc.config, "num_register_tokens", 0)
        Dhid    = self.enc.config.hidden_size

        # Optional 1x1 projection to reduce channel count
        self.proj = nn.Conv2d(Dhid, out_dim, 1) if out_dim is not None else nn.Identity()
        self.out_channels = out_dim if out_dim is not None else Dhid

        self.intensity_norm = intensity_norm
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    @torch.inference_mode() # disables autograd for speed & memory savings
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C_in, H, W, D] with C_in=1 or 3.
        Returns: [B, C_out, H, W, D]
        """
        assert x.ndim == 5, "Expected [B, C, H, W, D]"
        B, Cin, H, W, D = x.shape

        # ---- 1) Prepare 3-channel slices [B*D, 3, H, W] ----
        x = x#.float().to(self.device)

        # Intensity normalization (optional, per-volume min-max to [0,1])
        if self.intensity_norm == "minmax":
            vmin = x.amin(dim=(2,3,4), keepdim=True)
            vmax = x.amax(dim=(2,3,4), keepdim=True)
            x = (x - vmin) / (vmax - vmin + 1e-6)
            x = x.clamp(0, 1)

        # Tile grayscale to RGB if needed
        if Cin == 1:
            x = x.repeat(1, 3, 1, 1, 1)
        elif Cin != 3:
            raise ValueError(f"C_in={Cin} not supported; use 1 (grayscale) or 3.")

        # Collapse batch & depth into a 2D batch
        x2d = x.permute(0, 4, 1, 2, 3).reshape(B * D, 3, H, W)  # [B*D,3,H,W]

        # ---- 2) Pad H/W to patch size to avoid border loss ----
        pad_h = (self.ps - H % self.ps) % self.ps
        pad_w = (self.ps - W % self.ps) % self.ps
        if pad_h or pad_w:
            x2d = F.pad(x2d, (0, pad_w, 0, pad_h), mode="replicate")
        Hp, Wp = H + pad_h, W + pad_w

        # ---- 3) Imagenet-style normalization expected by DINOv3 ----
        x2d = (x2d - self.mean) / self.std

        # ---- 4) Encoder forward (frozen) ----
        out = self.enc(pixel_values=x2d)                 # last_hidden_state: [N, 1+R+Npatch, Dhid]
        tokens = out.last_hidden_state
        patches = tokens[:, 1 + self.R :, :]            # drop CLS + register tokens

        # ---- 5) Tokens -> patch grid -> 2D feature map per slice ----
        ph, pw = Hp // self.ps, Wp // self.ps
        grid = patches.unflatten(1, (ph, pw))           # [N, ph, pw, Dhid]
        grid = grid.permute(0, 3, 1, 2).contiguous()    # [N, Dhid, ph, pw]

        # Optional channel reduction
        grid = self.proj(grid)                          # [N, C_out, ph, pw]

        # Upsample back to (Hp, Wp) and unpad to (H, W)
        fmap2d = F.interpolate(grid, size=(Hp, Wp), mode="bilinear", align_corners=False)
        fmap2d = fmap2d[:, :, :H, :W]                   # [N, C_out, H, W]

        # ---- 6) Reassemble into volume [B, C_out, H, W, D] ----
        fmap = fmap2d.view(B, D, self.out_channels, H, W).permute(0, 2, 3, 4, 1).contiguous()
        return fmap

def build_MAE_model(roi_size, patch_size, module_path, model_cfg, device):
    # spec = importlib.util.spec_from_file_location("models", module_path)
    # module = importlib.util.module_from_spec(spec)
    # spec.loader.exec_module(module)

    # MAE3D = module.MaskedAutoencoderViT_3D_Adapted

    import sys
    sys.path.append(module_path)
    from AY_MAE.models import MaskedAutoencoderViT_3D_Adapted as MAE3D

    model = MAE3D(
        img_size=roi_size,
        patch_size=patch_size,
        in_chans=1,
        embed_dim=model_cfg["embed_dim"],
        depth=model_cfg["depth"],
        num_heads=model_cfg["num_heads"],
        decoder_embed_dim=model_cfg["decoder_embed_dim"],
        decoder_depth=model_cfg["decoder_depth"],
        decoder_num_heads=model_cfg["decoder_num_heads"],
        mlp_ratio=model_cfg["mlp_ratio"],
        norm_pix_loss=model_cfg["norm_pix_loss"],
    ).to(device)
    return model

def load_state(CHECKPOINT_PATH, device):
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)
    state = None
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "model_state_dict", "ema_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                state = ckpt[k];
                break
    if state is None: state = ckpt
    new_state = {(k.replace("module.", "") if k.startswith("module.") else k): v for k, v in state.items()}
    return new_state

def shuffle_patches(mask_patchs, ids_restore):
    ids_shuffle = torch.argsort(ids_restore, dim=1)
    patch_mask_enc_order = torch.gather(
        mask_patchs, dim=1, index=ids_shuffle
    )
    return patch_mask_enc_order# bring back the patches in the right order

def segment_patchification(segmentation,patch_size, ids_restore):
    # the segmentation is already the size of the padded image.
    # we want to pixelfy the segmentation to the size of the grid (ROI/patchsize), flatten and make sure that it is boolian(change later)
    B, C, W, D, H = segmentation.shape
    pooled = F.max_pool3d(segmentation, kernel_size=patch_size, stride=patch_size)
    patch_mask = pooled.view(B, -1)
    bool_mask = (patch_mask == 2).long() # what are the values?
    patch_mask_enc_order = shuffle_patches(bool_mask, ids_restore)
    return patch_mask_enc_order


class MAE_feature_extractor (nn.Module):
    def __init__(self, device, frozen_decoder):
        super(MAE_feature_extractor, self).__init__()

        # module_path = Path("/argusdata4/amity/Dev/AY_MAE/models.py")
        module_path = "/tcmldrive/users/sarah.teitz/"
        CHECKPOINT_PATH = "/tcmldrive/users/sarah.teitz/AY_MAE/runs/mae3d_12271/20251110_194841_bs32_lr0.001_mask0.9_mse/checkpoints/best.pth"

        self.roi_size   = (368, 30, 448)   # from your config
        self.patch_size = (23, 2, 28)     # from your config

        self.model_cfg = dict(
            embed_dim=768,
            depth=16,
            num_heads=16,
            decoder_embed_dim=384,
            decoder_depth=4,
            decoder_num_heads=16,
            mlp_ratio=4.0,
            norm_pix_loss=True,
            mask_ratio=0.0, # for classification!
        )

        self.MAE = build_MAE_model(self.roi_size, self.patch_size, module_path, self.model_cfg, device)
        new_state = load_state(CHECKPOINT_PATH, device)
        self.MAE.load_state_dict(new_state, strict=False)

        # parameters - adda a part for finetuning the decoder:
        for p in self.MAE.parameters(): p.requires_grad_(False) # frozen full model

        if not frozen_decoder: # unfreeze decoder with all its parts
            # for p in self.MAE.decoder_embed.parameters():
            #     p.requires_grad_(True)
            # for p in self.MAE.decoder_blocks.parameters():
            #     p.requires_grad_(True)
            # for p in self.MAE.decoder_norm.parameters():
            #     p.requires_grad_(True)
            # for p in self.MAE.decoder_pred.parameters():
            #     p.requires_grad_(True)
            for p in self.MAE.blocks.parameters():
                p.requires_grad_(True)
            for p in self.MAE.norm.parameters():
                p.requires_grad_(True)

        # for name, p in self.MAE.named_parameters():
        #     print(name, p.requires_grad)

        # if not frozen_decoder:
        #     for param in self.MAE.forward_decoder.parameters():
        #         param.requires_grad = True # unfrozen decoder for fine-tuning


    def forward(self, images):
        feature_maps = self.MAE(images)
        # print(len(feature_maps), feature_maps[0].shape, feature_maps[1].shape, feature_maps[2].shape, feature_maps[3].shape)
        return feature_maps[3]

class MAE_encoder(nn.Module):
    def __init__(self, device):
        super(MAE_encoder, self).__init__()

        # module_path = Path("/argusdata4/amity/Dev/AY_MAE/models.py")
        module_path = "/tcmldrive/users/sarah.teitz/"
        CHECKPOINT_PATH = "/tcmldrive/users/sarah.teitz/AY_MAE/runs/mae3d_12271/20251110_194841_bs32_lr0.001_mask0.9_mse/checkpoints/best.pth"

        self.roi_size   = (368, 30, 448)   # from your config
        self.patch_size = (23, 2, 28)     # from your config

        self.model_cfg = dict(
            embed_dim=768,
            depth=16,
            num_heads=16,
            decoder_embed_dim=384,
            decoder_depth=4,
            decoder_num_heads=16,
            mlp_ratio=4.0,
            norm_pix_loss=True,
            mask_ratio=0.0, # for classification!
        )

        self.MAE = build_MAE_model(self.roi_size, self.patch_size, module_path, self.model_cfg, device)
        new_state = load_state(CHECKPOINT_PATH, device)
        self.MAE.load_state_dict(new_state, strict=False)

        # freezing parameters:
        # encoder:
        for p in self.MAE.parameters():
            p.requires_grad_(False)
        # unfreeze the last part:
        # for p in self.MAE.norm.parameters():
        #     p.requires_grad_(True)
        # for p in self.MAE.blocks[-1].parameters():
        #     p.requires_grad_(True)

        # # decoder - always frozen
        # for p in self.MAE.decoder_embed.parameters(): # don't touch!
        #     p.requires_grad_(False)
        # for p in self.MAE.decoder_blocks.parameters(): # don't touch!
        #     p.requires_grad_(False)
        # for p in self.MAE.decoder_norm.parameters():
        #     p.requires_grad_(False)
        # for p in self.MAE.decoder_pred.parameters():
        #     p.requires_grad_(False)

    def forward(self, imgs):
        # get results from only the decoder:
        latent, _, ids_restore, _, _, _= self.MAE.forward_encoder(imgs, mask_ratio=0.0)
        feature_patches = latent[:, 1:, :]  # [B, L, E]

        return feature_patches, ids_restore, self.patch_size


def nnUnet_bottleneck(model_path="path_to_pretrained_nnunet"):
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
    )
    # Load pretrained nnU-Net model
    predictor.initialize_from_trained_model_folder(
        model_path,  # Path to the pretrained model
        use_folds=(0,)
    )
    model = predictor.network  # Get the full model
    encoder = model.encoder # get only the encoder

    # parameters:
    for p in encoder.parameters():
        p.requires_grad_(False)
    for p in encoder.stages[-1].parameters():
        p.requires_grad_(True)

    return encoder

################################### utilities #################################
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


class MRISegDataset(Dataset):
    def __init__(self, ids, labels, img_dir, seg_dir, img_shape):
        self.ids       = ids
        self.labels    = labels
        self.img_dir   = Path(img_dir)
        self.seg_dir   = Path(seg_dir)
        self.transforms = img_tranformations()
        self.img_shape = img_shape

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        pid = self.ids[i]
        short_id = pid[1:]
        # load MRI + segmentation (assumes .nii or .nii.gz)
        # img_nii = sitk.ReadImage(self.img_dir/f"{pid}.nii.gz")
        # 1) find the image
        img_folder = self.seg_dir / short_id
        img_files = sorted(img_folder.glob("*.nii*"))
        print(len(img_files), short_id)
        if len(img_files) == 0:
            print(f"[WARNING] No image for PID={pid!r} in {img_folder}")
            return None

        img_nii = sitk.ReadImage(img_files[0])
        seg_path = next((self.seg_dir / short_id/"seg").glob("*.nii*"))
        seg_nii = sitk.ReadImage(seg_path)

        #resampeling images:
        resamp_img = image_resampling(img_nii, self.img_shape)
        resamp_seg = segmentation_resampling(seg_nii, self.img_shape)

        #convert to numpy:
        img = sitk.GetArrayFromImage(resamp_img).astype(np.float32)   # shape (D,H,W)
        seg = sitk.GetArrayFromImage(resamp_seg).astype(np.float32)   # same shape

        # stack into two‐channel input: (2, D, H, W)
        x = np.stack([img, seg], axis=0)

        y = self.labels[i]  # shape (C,)

        if self.transforms:
            x = self.transforms(x)  # e.g. TorchIO, albumentations, etc.

        return torch.from_numpy(x), torch.from_numpy(y)

def skip_none_collate(batch):
    # batch is a list of [img, seg, label] or None
    batch = [b for b in batch if b is not None]
    if not batch:
        return None  # or raise if you really can’t proceed
    return default_collate(batch)


def crop_or_pad_collate(batch):
    # Find the maximum spatial shape in the batch (D, H, W)
    spatial_shapes = [subject['t2'].shape[1:] for subject in batch]
    max_shape = tuple(max(sizes) for sizes in zip(*spatial_shapes))

    D_max = max_shape[0]
    H_max = max_shape[1]
    W_max = max_shape[2]

    def roundup(v, d=128):return math.ceil(v / d) * d

    H_new = roundup(H_max, 128)
    W_new = roundup(W_max, 128)

    # Apply CropOrPad to each subject to match max_shape
    transform = tio.CropOrPad(target_shape= (D_max, H_new, W_new))

    padded_batch = []
    for subject in batch:
        padded_subject = transform(subject)
        padded_batch.append(padded_subject)

    # Stack the tensors into a batch
    batch_dict = {}
    for key in padded_batch[0].keys():
        batch_dict[key] = torch.stack([s[key].data for s in padded_batch])

    return batch_dict

class CropMask128(tio.Transform):
    def __init__(self, image_key='t2', seg_key='t2_seg'):
        super().__init__()
        self.image_key = image_key
        self.seg_key = seg_key

    def apply_transform(self, subject):
        segmentation = subject[self.seg_key]
        seg_tensor = segmentation.data  # shape [1, D, H, W]
        mask_3d = seg_tensor.squeeze(0) > 0  # shape [D, H, W]

        # 1) tight mask bbox
        coords = torch.nonzero(mask_3d, as_tuple=False)
        if coords.numel() == 0:
            # no foreground at all → skip cropping & just return the original subject
            return subject
        z0, y0, x0 = coords.min(0)[0].tolist()
        z1, y1, x1 = coords.max(0)[0].tolist()

        # 2) compute original sizes
        D = z1 - z0 + 1
        H = y1 - y0 + 1
        W = x1 - x0 + 1

        # 3) roundup H,W to next multiple of 128
        def roundup(v, d=128): return math.ceil(v / d) * d

        H_t = roundup(H)
        W_t = roundup(W)
        D_t = D  # you said keep Z tight

        # 4) compute how much to expand on each side
        dh = H_t - H
        dw = W_t - W
        dh0, dh1 = dh // 2, dh - dh // 2
        dw0, dw1 = dw // 2, dw - dw // 2

        # 5) new crop coords clamped to image
        D0, H0, W0 = subject.spatial_shape  # TorchIO stores (D, H, W)
        z0n, z1n = z0, z1  # no change in Z
        y0n = max(y0 - dh0, 0)
        y1n = min(y1 + dh1, H0)
        x0n = max(x0 - dw0, 0)
        x1n = min(x1 + dw1, W0)

        # 6) crop box in TorchIO order is (z0,z1, y0,y1, x0,x1)
        subject = tio.Crop((z0n, z1n, y0n, y1n, x0n, x1n))(subject)
        return subject

def CropToMask128(subject: tio.Subject) -> tio.Subject:
    seg_img = subject['t2_seg']
    seg_tensor = seg_img.data #shape [1, D, H, W]
    mask_3d = seg_tensor.squeeze(0) > 0 #shape [D, H, W]

    # 1) tight mask bbox
    coords = torch.nonzero(mask_3d, as_tuple=False)
    z0, y0, x0 = coords.min(0)[0].tolist()
    z1, y1, x1 = coords.max(0)[0].tolist()

    # 2) compute original sizes
    D = z1 - z0 + 1
    H = y1 - y0 + 1
    W = x1 - x0 + 1

    # 3) roundup H,W to next multiple of 128
    def roundup(v, d=128): return math.ceil(v / d) * d
    H_t = roundup(H)
    W_t = roundup(W)
    D_t = D  # you said keep Z tight

    # 4) compute how much to expand on each side
    dh = H_t - H
    dw = W_t - W
    dh0, dh1 = dh//2, dh - dh//2
    dw0, dw1 = dw//2, dw - dw//2

    # 5) new crop coords clamped to image
    _, _, D0, H0, W0 = subject.spatial_shape  # TorchIO stores (C, D, H, W)
    z0n, z1n = z0, z1  # no change in Z
    y0n = max(y0 - dh0, 0)
    y1n = min(y1 + dh1, H0)
    x0n = max(x0 - dw0, 0)
    x1n = min(x1 + dw1, W0)

    # 6) crop box in TorchIO order is (z0,z1, y0,y1, x0,x1)
    subject = tio.Crop((z0n, z1n, y0n, y1n, x0n, x1n))(subject)
    return subject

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
    # # weighted sampling:
        # sample_weights = label_weights(train_labels)
        #
        #
        # sampler = WeightedRandomSampler(
        #     weights=torch.as_tensor(sample_weights, dtype=torch.double),
        #     num_samples=len(sample_weights),  # draws per epoch
        #     replacement=True  # typical for oversampling
        # )
        # # remember to turn AP in validation to macro, shuffle to false and sampler to sampler.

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

############ models ###############

class FPN_classification(nn.Module):
    '''
    purpose of this model is to classify Crohn's Disease biomarkers based from MRI scans and segmentations
    '''
    def __init__(self, nnunet_pathway, pool_D, pool_H, pool_W, frozen_decoder,k, device, learn_disp = False):
        super(FPN_classification, self).__init__()
        # add any selves to here (space for using regestration/similarity models)

        # FPN backbone - probably should use a UNet for this:
        self.nnunet_feature_maps = nnUnet_feature_maps(nnunet_pathway, frozen_decoder)
        self.classification_head = classification_head(pool_D, pool_H, pool_W, k)
        # self.mask_ROI = DeformableRoIPoolingWithMask3D(out_size= (pool_D, pool_H, pool_W))
        self.mask_ROI = ROI_grid_sampler(k, device, learn_disp = learn_disp)

    def forward(self, img, seg, alpha_t=0.2):
        x1 = self.nnunet_feature_maps(img)
        x2 = self.mask_ROI(x1, seg)
        classifications = self.classification_head(x2)

        return classifications, x1




# class DINO_classification(nn.Module):
#     '''
#     purpose of this model is to classify Crohn's Disease biomarkers based from MRI scans and segmentations
#     '''
#     def __init__(self, pool_D, pool_H, pool_W, ckpt, out_dim):
#         super(DINO_classification, self).__init__()
#         # add any selves to here (space for using regestration/similarity models)
#
#         # FPN backbone - probably should use a UNet for this:
#         # self.encoder_decoder = get_pretrained_nnunet(nnunet_pathway)
#         self.dino_feature_maps = DINOv3VolumeFeatureExtractor(ckpt= ckpt, out_dim=out_dim)
#         self.classification_head = classification_head(pool_D, pool_H, pool_W)
#         self.mask_ROI = DeformableRoIPoolingWithMask3D(out_size= (pool_D, pool_H, pool_W))
#
#         self.pool_D = pool_D
#         self.pool_H = pool_H
#         self.pool_W = pool_W
#
#     def forward(self, img, seg):
#         x1 = self.dino_feature_maps(img)
#         x2 = self.mask_ROI(x1, seg)
#         classifications = self.classification_head(x2)
#
#         return classifications

 class DeformableRoIPoolingWithMask3D(nn.Module):
#     def __init__(self, out_size=(4, 4, 4), offset_channels=(8)):
#         """
#         out_size: the (D,H,W) of each pooled volume per class
#         offset_channels: you can adjust how many hidden channels your offset net uses
#         """
#         super().__init__()
#         self.out_size = out_size  # (out_d, out_h, out_w)
#         # a little 3D network to predict per-voxel offsets (dx,dy,dz)
#         self.offset_conv = nn.Sequential(
#             nn.Conv3d(1, offset_channels, kernel_size=3, padding=1),
#             nn.ReLU(inplace=True),
#             # nn.Conv3d(offset_channels[0], offset_channels[1], kernel_size=3, padding=1),
#             # nn.ReLU(inplace=True),
#             # nn.Conv3d(offset_channels[1], offset_channels[2], kernel_size=3, padding=1),
#             # nn.ReLU(inplace=True),
#             nn.Conv3d(offset_channels, 3, kernel_size=3, padding=1),
#         )
#
#         # pre-build the canonical sampling grid in [-1..1]
#         # shape [1, out_d, out_h, out_w, 3]
#         gz, gy, gx = torch.meshgrid(
#             torch.linspace(-1, 1, out_size[0]),
#             torch.linspace(-1, 1, out_size[1]),
#             torch.linspace(-1, 1, out_size[2]),
#             indexing="ij"
#         )
#         self.register_buffer("base_grid", torch.stack((gx, gy, gz), dim=-1)[None, ...])
#
#     def forward(self, x: torch.Tensor, mask: torch.LongTensor, return_debug: bool = False,debug_first_batch_only: bool = True):
#         """
#         x:    [B, C,  D,  H,  W]  feature volume
#         mask: [B,   D,  H,  W]    integer labels in {0..num_classes-1}
#
#         returns:  [B, num_classes, C, out_d, out_h, out_w]
#         """
#         B, C, D, H, W = x.shape
#         num_classes = int(mask.max().item() )+ 1  # or pass in as constructor
#         # print(torch.unique(mask))
#
#         # turn [B,D,H,W] into one-hot [B, num_classes, D, H, W]
#         mask_1hot = F.one_hot(mask.squeeze(1).to(torch.long), num_classes).permute(0, 4, 1, 2, 3).float()
#
#         outputs = []
#         for b in range(B):
#             per_class_feats = []
#             for cls in range(num_classes):
#                 # 1) isolate that class
#                 m = mask_1hot[b: b + 1, cls: cls + 1]  # [1,1,D,H,W]
#                 feat = x[b: b + 1] * m  # [1,C,D,H,W]
#
#                 # 2) resize to (out_d,out_h,out_w)
#                 feat_rs = F.interpolate(
#                     feat,
#                     size=self.out_size,
#                     mode="trilinear",
#                     align_corners=False,
#                 )  # [1,C,od,oh,ow]
#
#                 # 3) compute a simple ROI “heatmap” by averaging channels
#                 pooled = feat_rs.mean(dim=1, keepdim=True)  # [1,1,od,oh,ow]
#
#                 # 4) predict offsets
#                 offsets = self.offset_conv(pooled).permute(0,2,3,4,1)  # [1,3,od,oh,ow]
#
#                 # 5) build sampling grid + apply offsets
#                 grid = (self.base_grid + offsets).clamp(-1, 1)
#                 # [1,od,oh,ow,3]
#
#                 # 6) sample
#                 deformed = F.grid_sample(
#                     feat_rs, grid, mode="bilinear",
#                     padding_mode="border", align_corners=False
#                 )  # [1,C,od,oh,ow]
#                 per_class_feats.append(deformed)
#
#             # stack per-class: [num_classes, C, od,oh,ow] → then add batch dim
#             outputs.append(torch.cat(per_class_feats, dim=0)[None, ...])
#
#         # final shape: [B, num_classes, C, od,oh,ow]
#         return torch.cat(outputs, dim=0)


# class DINO_GeM_classification(nn.Module):
#     def __init__(self, ckpt, out_dim, in_channels):
#         super(DINO_GeM_classification, self).__init__()
#         self.dino_feature_maps = DINOv3VolumeFeatureExtractor(ckpt=ckpt, out_dim=out_dim)
#         self.GeM_head = GeM_IrregularClassifier(in_channels)
#
#     def forward(self, img, seg):
#         x1 = self.dino_feature_maps(img)
#         x2 = self.GeM_head(x1, seg)
#         classifications = x2
#
#         return classifications


# class MAE_classification(nn.Module):
#     def __init__(self, device, frozen_decoder, in_channels):
#         super(MAE_classification, self).__init__()
#
#         self.MAE = MAE_feature_extractor(device,frozen_decoder)
#         self.GeM_head = GeM_IrregularClassifier(in_channels)
#
#     def forward(self, img, seg):
#         feature_maps = self.MAE(img)
#         classifications = self.GeM_head(feature_maps, seg)
#         return classifications, feature_maps

# class MAE_encoder_classification(nn.Module):
#     def __init__(self, device, num_classes, simple_pooling):
#         super(MAE_encoder_classification, self).__init__()
#         '''
#         what do I want from this? I want to do several classification per organ (several organs), where each one has a
#         different number of classifications that are relevant to that sub-organ.
#         how to input the different segmentations into the bottle neck? maybe by using the tokens related to those segments?
#
#         '''
#         self.MAE_encoder = MAE_encoder(device)
#         self.encoder_class_head = MAE_encoder_classification_head(num_classes, simple_pooling)
#     def forward(self, img, seg):
#         feature_patches, ids_restore, patch_size = self.MAE_encoder(img)
#         classifications = self.encoder_class_head(feature_patches, ids_restore, patch_size, seg)
#         return classifications, feature_patches


class nnUnet_encoder_classification(nn.Module):
    def __init__(self, nnunet_path, in_channels, label_num):
        super(nnUnet_encoder_classification, self).__init__()
        '''
        encoder only nnunet feature extractor. segmentations are down-sampled. bottleneck is used for the classification 
        '''
        self.nnUnet_encoder = nnUnet_bottleneck(model_path=nnunet_path)
        self.GEM_head = nnUnet_bottleneck_classification_head(in_channels, label_num)

    def forward(self, img, seg):
        bottleneck = self.nnUnet_encoder(img)
        classification = self.GEM_head(bottleneck, seg)
        return classification, bottleneck

# class nnUnet_GWAP_classification(nn.Module):
#     def __init__(self, nnunet_pathway,frozen_decoder, in_channels, num_classes):
#         super(nnUnet_GWAP_classification, self).__init__()
#         self.nnunet_feature_maps = nnUnet_feature_maps(nnunet_pathway, frozen_decoder)
#         self.GeM_head = GWAP_classification_head(in_channels, num_classes)
#
#     def forward(self, img, seg):
#         x1 = self.nnunet_feature_maps(img)
#         x2 = self.GeM_head(x1, seg)
#         classifications = x2
#
#         return classifications, x1

class GEM_multiple_T2_T2_classification(nn.Module):
    def __init__(self, nnunet_pathway_t2, frozen_decoder, in_channels,label_num):
        super(GEM_multiple_T2_T2_classification, self).__init__()
        self.nnunet_feature_maps1 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.nnunet_feature_maps2 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.GEM_head = t1_t2_GEM_head(in_channels, label_num)

    def forward(self, t1, t2, seg):
        t1_1, t1_2, t1_3, t1_4, t1_5, t1_6 = self.nnunet_feature_maps1(t1)
        t2_1,t2_2, t2_3, t2_4, t2_5, t2_6 = self.nnunet_feature_maps2(t2)
        classification = self.GEM_head(seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1,t2_2, t2_3, t2_4, t2_5)
        return classification, t1_1

class GEM_levels_classification(nn.Module):
    def __init__(self, nnunet_pathway, frozen_decoder, levels_num, label_num ):
        super(GEM_levels_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)
        self.GEM_head = GeM_levels_feature_maps_classifier(levels_num, label_num)

    def forward(self, img, seg):
        feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6 = self.nnunet_feature_maps(img)
        classification = self.GEM_head([feature_maps1, feature_maps2, feature_maps3,feature_maps4, feature_maps5, feature_maps6], seg)
        return classification, feature_maps1

class GeM_classification(nn.Module):
    def __init__(self, nnunet_pathway, pool_D, pool_H, pool_W, frozen_decoder, in_channels, num_classes):
        super(GeM_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps(nnunet_pathway, frozen_decoder)
        self.GeM_head = GeM_IrregularClassifier(in_channels, num_classes)

    def forward(self, img, seg):
        x1 = self.nnunet_feature_maps(img)
        x2 = self.GeM_head(x1, seg)
        classifications = x2

        return classifications, x1

class classification_head(nn.Module):
    def __init__(self, pool_D, pool_H, pool_W,k):
        super(classification_head, self).__init__()
        #add in more classes/segments as needed

        # self.colon_head = nn.Sequential(nn.Conv3d(in_channels=32, out_channels=1, kernel_size=1),
        #     nn.ReLU(),nn.Flatten(), nn.Linear(pool_D * pool_H * pool_W, 3))

        self.ileum_head = nn.Sequential(
            nn.Conv3d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(in_channels=32, out_channels=32, kernel_size=3, padding=1, stride=2),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(in_channels=32, out_channels=1, kernel_size=1),
            nn.Flatten(), nn.Linear((pool_D//8) * (pool_H//8) * (pool_W//8), 9))

        self.ileum_head_fast = nn.Sequential(
            nn.MaxPool3d(2),
            nn. Conv3d(in_channels=32, out_channels=16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=16, out_channels=8, kernel_size=3, padding=1),
            nn.GroupNorm(8,8),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=8, out_channels=1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(), nn.Linear((pool_D // 8) * (pool_H // 8) * (pool_W // 8), 9)
        )

        self.ileum_head_long = nn.Sequential(
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=32, out_channels=16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=16, out_channels=8, kernel_size=3, padding=1),
            nn.GroupNorm(8, 8),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=8, out_channels=8, kernel_size=3, padding=1),
            nn.GroupNorm(8, 8),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=8, out_channels=1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(), nn.Linear((pool_D // 4) * (pool_H // 4) * (pool_W // 4), 9)
        )

        self.ileum_head_small = nn.Sequential(
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=32, out_channels=16, kernel_size=3, padding=1),
            nn.GroupNorm(8, 16),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(in_channels=16, out_channels=1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(), nn.Linear((pool_D // 16) * (pool_H // 16) * (pool_W // 16), 9)
        )

        self.ileum_head_simple =  nn.Sequential(nn.Conv3d(in_channels=32, out_channels=1, kernel_size=1),
            nn.ReLU(),nn.Flatten(), nn.Linear(pool_D * pool_H * pool_W, 9))

        self.ileum_head_NLP = nn.Sequential(
            # add 1x1 convolution
            nn.Conv1d(in_channels=32, out_channels=6, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=6, out_channels=6, kernel_size=k),
            nn.ReLU(),
            nn.Flatten(), nn.Linear(6, 6))

        self.ileum_head_NLP1 = nn.Sequential(
            # add 1x1 convolution
            nn.Conv1d(in_channels=32, out_channels=1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(), nn.Linear(k, 1))

        self.ileum_head_full = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=1, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(k, 512),
            nn.ReLU(),
            # nn.Dropout(0.5),
            nn.Linear(512, 1)
        )

        # self.cecum_head = nn.Sequential(nn.Conv3d(in_channels=32, out_channels=1, kernel_size=1),
        #     nn.ReLU(),nn.Flatten(), nn.Linear(pool_D * pool_H * pool_W, 1))
        # self.sigmoid_head = nn.Sequential(nn.Conv3d(in_channels=32, out_channels=1, kernel_size=1),
        #     nn.ReLU(),nn.Flatten(), nn.Linear(pool_D * pool_H * pool_W, 2))

    def forward(self, x):
        ileum = self.ileum_head_full(x[:, 2:3].squeeze(1)) # was fast, couldn't get better than 0.419 in AP
        # cecum = self.cecum_head(x[:, 5:6].squeeze(1))
        # colon = self.colon_head(x[:, 1:2].squeeze(1))
        # sigmoid = self.sigmoid_head(x[:, 6:7].squeeze(1))
        classifications = torch.cat([ileum], dim=1) #cecum, colon, sigmoid
        return classifications

# if model_name == 'FPN_classification':
#     model = FPN_classification(pretrain_nnunet_path, pool_D, pool_H, pool_W, frozen_decoder, k_sample_points, device, learn_disp = learn_disp).to(device)
#     collate_multiples = (128,128,16)
# elif model_name == 'DINO_classification':
#     model = DINO_classification(pool_D, pool_H, pool_W, Dino_path, feature_mps_num).to(device)
#     collate_multiples = (16,16,16)
# elif model_name == 'DINO_GeM_classification':
#     model = DINO_GeM_classification(Dino_path, feature_mps_num, in_channels).to(device)
#     collate_multiples = (16,16,16)
# elif model_name == 'MAE_classification':
#     model = MAE_classification(device, frozen_decoder, in_channels).to(device)
#     collate_multiples = (448,368,30)
# elif model_name == 'MAE_encoder':
#     # os.environ["MPLBACKEND"] = "Agg"  # must be set before importing pyplot anywhere
#     model = MAE_encoder_classification(device, num_classes, simple_pooling).to(device)
#     collate_multiples = (1, 1, 1) # 28,23,2 (448,368,30)
# elif model_name == 'nnUnet_encoder':
#     model = nnUnet_encoder_classification(pretrain_nnunet_path, in_channels, num_classes).to(device)
#     collate_multiples = (128, 128, 16)
# # elif model_name == 'GWAP_classification':
# #     model = nnUnet_GWAP_classification(pretrain_nnunet_path, frozen_decoder, in_channels, num_classes ).to(device)
# #     collate_multiples = (128, 128, 16)
# elif model_name == 'levels_classification':
#     model = GEM_levels_classification(pretrain_nnunet_path, frozen_decoder, levels_num, num_classes).to(device)
#     collate_multiples = (128, 128, 16)
# elif model_name == 't2_t2_classification':
#     model = GEM_multiple_T2_T2_classification(pretrain_nnunet_path, frozen_decoder,
#                                               in_channels, num_classes).to(device)
#     collate_multiples = (128, 128, 16)
#     if_add_t1 = True
# if model_name == 'GeM_classification':
#     model = GeM_classification(pretrain_nnunet_path, pool_D, pool_H, pool_W, frozen_decoder, in_channels, num_classes).to(device)
#     collate_multiples = (128, 128, 16)
spacing = [1,1,5] if 'MAE' in model_name
permute_orientation =  (0,1,3,4,2) if 'MAE' in model_name else (0,1,4,2,3)


########## grid smapller ############## - will get changed to GeM&classification
# turn the coords into a grid (so it can be an input for later displacement):
def dhw_to_grid_normalized(idx_dhw: torch.Tensor, feat_shape_dhw, align_corners=False):
    """
    feat_shape_dhw: (D_f, H_f, W_f) of the FEATURE MAP you will sample.
    Returns grid points as (1, N, 1, 1, 3) in (x,y,z) with range [-1,1] for F.grid_sample(5D).
    """
    Bf, Cf, Df, Hf, Wf = map(float, feat_shape_dhw)
    # print(f' feature map shape {idx_dhw.shape}')
    d = idx_dhw[:, 2].float()
    h = idx_dhw[:, 3].float()
    w = idx_dhw[:, 4].float()

    if align_corners:
        # centers map to i/(size-1)*2-1
        z = (d / max(Df - 1, 1)) * 2 - 1
        y = (h / max(Hf - 1, 1)) * 2 - 1
        x = (w / max(Wf - 1, 1)) * 2 - 1
    else:
        # centers map to (2*(i+0.5)/size - 1)
        z = (2.0 * (d + 0.5) / Df) - 1.0
        y = (2.0 * (h + 0.5) / Hf) - 1.0
        x = (2.0 * (w + 0.5) / Wf) - 1.0

    grid = torch.stack([x, y, z], dim=1)         # (N,3) in (x,y,z) order
    # print(f' grid shape after x,y,z stack {grid.shape}')
    grid = grid[None, :, None, None, :]          # (1, N, 1, 1, 3) for 5D grid_sample
    return grid

# sanity check:
def sanity_displacement(joint_grid, mask):
    # print(mask.shape)
    sampled = F.grid_sample(
        mask.float(), joint_grid, mode="nearest",
        padding_mode="border", align_corners=False
    )  # [1,C,od,oh,ow]
    # print(sampled)
    sampled_squeezed = sampled.squeeze(-1).squeeze(-1)  # [B,C,N]
    print(torch.unique(sampled_squeezed))


# sample from mask and create a grid
def build_base_grid(mask, cls,k):
    '''
    create a basic grid only from the sampled points within the segmentation.
    :param mask:
    :param cls:
    :param k:
    :return:
    '''
    coords = torch.argwhere(mask == cls)
    # sample uniformly without return:
    # print(coords.shape, k)
    perm = torch.randperm(coords.shape[0])[:int(k)]
    sampled_coords = coords[perm]
    # print(sampled_coords.shape)
    base_grid = dhw_to_grid_normalized(sampled_coords, mask.shape)
    return base_grid, sampled_coords

# clamp magnitude of displacement, so it would stay inside of mask:
def clamp_displacements_to_mask(base_grid, points_xy, dist_map, eps=0.5):
    """
    points_xyz: (B, N, 3) points in pixel coords (x,y,z)
    disp_xyz:   (B, N, 3) learned displacements (dx,dy,dz) in pixels
    dist_map:  (B, 1, D, H, W) inside distance-to-boundary (pixels). Outside=0.
    eps:       safety margin (pixels)
    Returns:   (B, N, 3) clamped displacements (not normalized to [-1,1]
    """
    B, N = points_xy.shape

    # grid_sample expects (B,C,D,H,W) + grid
    dist_at_pts = F.grid_sample(dist_map, base_grid, mode='bilinear', align_corners=True).squeeze(-1).squeeze(-1).squeeze(1)
    # dist_at_pts = dist_at_pts.view(B, N)  # (B,N)

    # Compute allowed step size and scale
    # Allowed step length = distance-to-boundary minus margin
    max_step = torch.clamp(dist_at_pts - eps, min=0.0)  # (B,N)

    return max_step.unsqueeze(-1)  # (B,N,1)

def edt3d_from_mask(mask_3d, device=None, dtype=torch.float32):
    """
    mask_3d: (D, H, W) torch.bool/uint8/int OR numpy bool/uint8/int
             True/1 means inside the mask.
    returns: (1,1,D,H,W) torch tensor with inside EDT in voxel units (outside = 0).
    """
    if isinstance(mask_3d, torch.Tensor):
        mask_np = mask_3d.detach().cpu().numpy() > 0
    else:
        mask_np = np.asarray(mask_3d) > 0

    dist = distance_transform_edt(mask_np).astype(np.float32)
    dist[~mask_np] = 0.0
    dist_t = torch.from_numpy(dist)[None, None]  # (1,1,D,H,W)
    if device is not None:
        dist_t = dist_t.to(device=device, dtype=dtype)
    else:
        dist_t = dist_t.to(dtype=dtype)
    return dist_t.squeeze(0).squeeze(0)



# ROI grid sample (with displacements!)
class ROI_grid_sampler(nn.Module):
    def __init__(self, k = None, device = None, learn_disp = False ):
        super(ROI_grid_sampler, self).__init__()
        self.k = k
        self.device = device
        self.learn_disp = learn_disp

        # single displacement for each k point in the model, that it is good for all the feature maps. [B, N, C] -> [B, N, 3]
        self.displacement_model = nn.Sequential(
            nn.Linear(32, 64), nn.ReLU(inplace=True),
            nn.Linear(64,64), nn.ReLU(inplace=True),
            nn.Linear(64, 3))

        self.displacement_magnitude_model = nn.Sequential(nn.Linear(32, 1), nn.Sigmoid()) # get results between 0 and 1

    def forward(self, x, mask):
        '''
        :param x: feature maps
        :param mask: masks with different segmentation of the intestines
        :return: features for
        '''
        B, C, D, H, W = x.shape
        num_classes = int(mask.max().item()) + 1  # or pass in as constructor

        outputs = []
        for b in range(B):
            per_class_feats = []
            for cls in range(num_classes):
                # class_mask = mask_1hot[b: b + 1, cls: cls + 1] # [1,1,D,H,W]
                base_grid, sampled_coords = build_base_grid(mask, cls, self.k) # (1, N, 1, 1, 3), [B,N,3]

                deformed = F.grid_sample(
                    x, base_grid, mode="bilinear",
                    padding_mode="border", align_corners=False
                )  # [B,C,N,1,1]
                deformed_squeezed = deformed.squeeze(-1).squeeze(-1) #[B,C,N]

                # input the displacement model here:
                if self.learn_disp == True:
                    # disp unit vector:
                    deformed_permuted = deformed_squeezed.transpose(1,2) # [B,N,C]
                    disp_coords = self.displacement_model(deformed_permuted).squeeze(0) # get (N,3) out of this, a displacement for each point (not for each feature map)
                    norms = torch.linalg.norm(disp_coords, dim=1, keepdim=True)
                    disp_coords_norm = disp_coords/norms # normalize the displacement to a unit vector
                    #dist_map:
                    dist_map = edt3d_from_mask(mask, device=self.device)
                    # disp magnitude:
                    magnitude = self.displacement_magnitude_model(deformed_permuted).squeeze(0) # [N,1] - between 0-1
                    scaled_magnitude = clamp_displacements_to_mask(base_grid, sampled_coords, dist_map)*magnitude # [1,k,1]
                    if sampled_coords.size(0) == 0:
                        new_grid = base_grid
                    else:
                        new_points = sampled_coords + torch.cat([torch.ones(disp_coords.size(0),2, device=self.device),(disp_coords_norm*scaled_magnitude).squeeze(0)],dim=1)
                        new_grid = dhw_to_grid_normalized(new_points, mask.shape) # turn the new points into a grid for sampling
                    # sanity check:
                    sanity_displacement(new_grid, mask)
                    # sample from feature maps:
                    sampled = F.grid_sample(
                        x, new_grid, mode="bilinear",
                        padding_mode="border", align_corners=False
                    )  # [B,C,N,1,1]
                    sampled_squeezed = sampled.squeeze(-1).squeeze(-1)  # [B,C,N]
                    # if there wasn't a segmentation or if the segmentation had less voxels than k:
                    if sampled_squeezed.size(-1) == 0:
                        sampled_squeezed = torch.zeros(B, C, self.k).to(self.device)
                    if sampled_squeezed.size(-1) < self.k:
                        padding = self.k - sampled_squeezed.size(-1)
                        sampled_squeezed = F.pad(sampled_squeezed, (0, padding), mode="constant", value=0)

                    per_class_feats.append(sampled_squeezed)
                else:
                    # if there wasn't a segmentation or if the segmentation had less voxels than k:
                    if deformed_squeezed.size(-1) == 0:
                        deformed_squeezed = torch.zeros(B, C, self.k).to(self.device)
                    if deformed_squeezed.size(-1) < self.k:
                        padding = self.k - deformed_squeezed.size(-1)
                        deformed_squeezed = F.pad(deformed_squeezed, (0, padding), mode="constant", value=0)
                    per_class_feats.append(deformed_squeezed)

            # stack per-class: [num_classes, C, N] → then add batch dim
            outputs.append(torch.cat(per_class_feats, dim=0)[None, ...])

        # final shape: [B, num_classes, C, N]
        return torch.cat(outputs, dim=0)

def pad_failsafe(x: torch.Tensor, patch_size=(23,2,28), value=0):
    """
    x: [B, 1, W, D, H]
    Pads D/H/W on the end so each becomes divisible by patch_size.
    Returns padded tensor and (pad_d, pad_h, pad_w).
    """
    if x.dim() == 4:
        x = x.unsqueeze(1)  # [B,1,D,H,W]

    _, _, W, D, H = x.shape
    pW, pD, pH = patch_size

    pad_w = (pW - (W % pW)) % pW
    pad_d = (pD - (D % pD)) % pD
    pad_h = (pH - (H % pH)) % pH

    # F.pad for 5D uses (W_left,W_right,H_left,H_right,D_left,D_right)
    x = F.pad(x, (0, pad_w, 0, pad_d, 0, pad_w), value=value)
    return x, (pad_w, pad_d, pad_h)


def shuffle_patches(mask_patchs, ids_restore):
    ids_shuffle = torch.argsort(ids_restore, dim=1)
    patch_mask_enc_order = torch.gather(
        mask_patchs, dim=1, index=ids_shuffle
    )
    return patch_mask_enc_order# bring back the patches in the right order

def segment_patchification(segmentation,patch_size, ids_restore):
    # the segmentation is already the size of the padded image.
    # we want to pixelfy the segmentation to the size of the grid (ROI/patchsize), flatten and make sure that it is boolian(change later)
    B, C, H, W, D = segmentation.shape
    # fail safe:
    if H% patch_size[0] != 0 or W%patch_size[1] !=0 or D%patch_size[2] != 0:
        segmentation, _ = pad_failsafe(segmentation, patch_size)
    pooled = F.max_pool3d(segmentation.float(), kernel_size=patch_size, stride=patch_size)
    patch_mask = pooled.view(B, -1)
    bool_mask = (patch_mask == 2).long() # what are the values?
    # sanity check:
    L = patch_mask.shape[1]
    print("ids_restore shape:", ids_restore.shape, flush=True)
    print("ids_restore min/max:", ids_restore.min().item(), ids_restore.max().item(), flush=True)
    print("Computed L:", L, flush=True)
    print("segmentations shape:", segmentation.shape, flush=True)
    print("patch_size:", patch_size, flush=True)

    # print(L, ids_restore.shape[1])
    assert ids_restore.min() >= 0
    assert ids_restore.max() < L
    # continue:
    patch_mask_enc_order = shuffle_patches(bool_mask, ids_restore)
    return patch_mask_enc_order

class MAE_encoder_classification_head(nn.Module):
    def __init__(self, num_classes, simple_pooling, embeded_dim = 768, hidden = 128):
        super(MAE_encoder_classification_head, self).__init__()
        self.simple_pooling = simple_pooling
        self.Attention_Pool = nn.Sequential(nn.Linear(embeded_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1))

        self.classification_head = nn.Sequential(
            nn.Linear(embeded_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(128, num_classes)
        )

    def forward(self, feature_patches, ids_restore, patch_size, segmentations):
        # get feature patches that match sementations:
        segment_patches = segment_patchification(segmentations, patch_size=patch_size, ids_restore=ids_restore)
        # sanity check:
        if segment_patches.shape[1] != feature_patches.shape[1]:
            print(segment_patches.shape[1], feature_patches.shape[1])
        # select relevent patches, discard the rest
        if self. simple_pooling:
            masked_feature_patches = feature_patches[segment_patches.bool()].unsqueeze(0)
            # pool:
            pooled_features = masked_feature_patches.mean(dim=1) # fix this to a learned pooling
        else:
            feature_map_scores = self.Attention_Pool(feature_patches).squeeze(-1)
            feature_map_scores = feature_map_scores.masked_fill(~segment_patches.bool(), float("-inf"))
            softmax_score = F.softmax(feature_map_scores, dim=1)
            pooled_features = torch.sum(feature_patches * softmax_score.unsqueeze(-1), dim=1)


        # classifiy:
        classifications = self.classification_head(pooled_features)
        return classifications



class nnUnet_bottleneck_classification_head(nn.Module):
    def __init__(self, in_channels, label_num):
        super(nnUnet_bottleneck_classification_head, self).__init__()
        '''
        sub sample the segmentation, continue like it is GEM
        '''
        self.GEM_head = GeM_multiple_feature_maps_classifier(in_channels, num_classes=label_num)

    def forward(self, bottleneck, seg):
        downsampled_bottleneck_seg = F.max_pool3d(seg.float(), kernel_size=(4,64,64), stride=(4,64,64))
        downsampled_feature_map_seg = F.max_pool3d(seg.float(), kernel_size=(4, 32, 32), stride=(4, 32, 32))
        # print(downsampled_feature_map_seg.shape, bottleneck[-2].shape)
        classification = self.GEM_head(bottleneck[-1], downsampled_bottleneck_seg, bottleneck[-2], downsampled_feature_map_seg)
        return classification

# class GWAP(nn.Module):
#     def __init__(self, in_channels, init_alpha=1, eps = 1e-12):
#         super(GWAP, self).__init__()
#
#         self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))
#         self.eps = eps
#         self.attention = nn.Conv3d(in_channels, 1, kernel_size=1)
#
#     def forward(self, x, mask=None):
#         """
#         x:    (B, C, H, W, D)
#         mask: (B, 1, H, W, D) or (B, H, W) or (B, 1, H, W) float/bool
#               1/True = keep, 0/False = ignore
#         returns: (B, C)
#         """
#         B, C, H, W, D = x.shape
#         x_flat = x.view(B, C, -1)  # (B, C, HWD)
#         scores = self.attention(x)
#         # logits = self.alpha * x_flat
#
#         # Set masked-out logits to a very negative number so softmax ~ 0 there
#         logits = scores.masked_fill(~mask.bool(), self.eps)
#         weights = F.softmax(scores.view(B, 1, -1), dim=2)
#         weights = weights.view(B, 1, H, W, D)
#         # weights = F.softmax(logits, dim=-1)  # (B, C, HWD)
#         weighted_features = x * weights
#         pooled_output = torch.sum(weighted_features, dim=(2, 3, 4))
#
#         # out = (weights * x_flat).sum(dim=-1)  # (B, C)
#
#         return pooled_output
#
#
#
# class GWAP_classification_head(nn.Module):
#     def __init__(self, in_channels, label_num):
#         super(GWAP_classification_head, self).__init__()
#         self.pool = GWAP(in_channels)
#         # self.bn = nn.BatchNorm1d(in_channels) # not useful when accumulating gradients
#         self.fc = nn.Linear(in_channels, label_num)
#
#     def forward(self, feats, mask):  # feats from your ResNet stage
#         # when I'll add the colon, I will need to pool per segmentation and then fc for each and then concatenate
#         z = self.pool(feats, mask)  # [B,C]
#         # z = self.bn(z)
#         return self.fc(z)  # [B,num_classes]

# class T1_T2_divided_classification(nn.Module):
#     def __init__(self, in_channels, num_classes=1, p_init=0.3, shared_classes=5):
#         super(T1_T2_divided_classification, self).__init__()
#         self.t1pool1 = MaskedGeMPool(p=p_init)
#         self.t1pool2 = MaskedGeMPool(p=p_init)
#         self.t1pool3 = MaskedGeMPool(p=p_init)
#         self.t1pool4 = MaskedGeMPool(p=p_init)
#         self.t1pool5 = MaskedGeMPool(p=p_init)
#         self.t2pool1 = MaskedGeMPool(p=p_init)
#         self.t2pool2 = MaskedGeMPool(p=p_init)
#         self.t2pool3 = MaskedGeMPool(p=p_init)
#         self.t2pool4 = MaskedGeMPool(p=p_init)
#         self.t2pool5 = MaskedGeMPool(p=p_init)
#
#         self.a1 = nn.Parameter(torch.tensor(0.8))
#         self.a2 = nn.Parameter(torch.tensor(0.8))
#         self.a3 = nn.Parameter(torch.tensor(0.8))
#         self.a4 = nn.Parameter(torch.tensor(0.8))
#         self.a5 = nn.Parameter(torch.tensor(0.8))
#
#         self.inflammation_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.fistula_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.mesenteric_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels//2, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.stenosis_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.comb_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels//2, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.thickness_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.enhancement_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels//2, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#         self.prestenotic_head = nn.Sequential(                # two layers
#                   nn.Dropout(p=0.2),
#                   nn.Linear(in_channels, 512),
#                   nn.ReLU(),
#                   nn.Dropout(p=0.2),
#                   nn.Linear(512, 1),
#                   )
#
#     def forward(self, mask1, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4,
#                 t2_5):  # feats from your ResNet stage
#         # when I'll add the colon, I will need to pool per segmentation and then fc for each and then concatenate
#         mask2 = F.max_pool3d(mask1.float(), kernel_size=(1, 2, 2), stride=(1, 2, 2))
#         mask3 = F.max_pool3d(mask1.float(), kernel_size=(1, 4, 4), stride=(1, 4, 4))
#         mask4 = F.max_pool3d(mask1.float(), kernel_size=(2, 8, 8), stride=(2, 8, 8))
#         mask5 = F.max_pool3d(mask1.float(), kernel_size=(4, 16, 16), stride=(4, 16, 16))
#         z_11 = self.t1pool1(t1_1, mask1)  # [B,C]
#         z_12 = self.t1pool2(t1_2, mask2)
#         z_13 = self.t1pool3(t1_3, mask3)
#         z_14 = self.t1pool4(t1_4, mask4)
#         z_15 = self.t1pool5(t1_5, mask5)
#         z_21 = self.t2pool1(t2_1, mask1)  # [B,C]
#         z_22 = self.t2pool2(t2_2, mask2)
#         z_23 = self.t2pool3(t2_3, mask3)
#         z_24 = self.t2pool4(t2_4, mask4)
#         z_25 = self.t2pool5(t2_5, mask5)
#         # z_all = torch.cat((z_11, z_12, z_13, z_14, z_15, z_21, z_22, z_23, z_24, z_25), dim=1)
#         z_t1 = torch.cat((z_11, z_12, z_13, z_14, z_15),dim=1)
#         z_t2 = torch.cat((z_21, z_22,z_23,z_24,z_25),dim=1)
#         # z_all = torch.cat(((1-self.a)*z_t1, self.a*z_t2), dim=1)
#
#         # some classes are only relevant to t1 images, like comb sign and enhancement:
#         class_inflammation = self.inflammation_head(torch.cat(((1-self.a1)*z_t1, self.a1*z_t2), dim=1))
#         class_fistula = self.fistula_head(torch.cat(((1-self.a2)*z_t1, self.a2*z_t2), dim=1))
#         class_mesenteric = self.mesenteric_head(z_t2)
#         class_stenosis = self.stenosis_head(torch.cat(((1-self.a3)*z_t1, self.a3*z_t2), dim=1))
#         class_comb = self.comb_head(z_t1)
#         class_thickness = self.thickness_head(torch.cat(((1-self.a4)*z_t1, self.a4*z_t2), dim=1))
#         class_enhancement = self.enhancement_head(z_t1)
#         class_prestenotic = self.prestenotic_head(torch.cat(((1-self.a5)*z_t1, self.a5*z_t2), dim=1))
#         # concatenate all the classes:
#         classification = torch.cat((class_inflammation,class_fistula,class_mesenteric,class_stenosis,class_comb,class_thickness,class_enhancement, class_prestenotic), dim=1)
#         return classification

# - no modality classification heads:
# nn.Sequential(                       # three layers
            #             nn.Dropout(p=0.2),
            #             nn.Linear(in_channels, 512),
            #             nn.ReLU(),
            #             nn.Dropout(p=0.2),
            #             nn.Linear(512, 128),
            #             nn.ReLU(),
            #             nn.Dropout(p=0.2),
            #             nn.Linear(128, 1)
            #                 )
            # nn.Sequential(                       # four layers
            #             nn.Dropout(p=0.2),
            #             nn.Linear(in_channels, 512),
            #             nn.ReLU(),
            #             nn.Dropout(p=0.2),
            #             nn.Linear(512, 256),
            #             nn.ReLU(),
            #             nn.Dropout(p=0.2),
            #             nn.Linear(256, 64),
            #             nn.ReLU(),
            #             nn.Dropout(p=0.2),
            #             nn.Linear(64, 1)
            #                 )

class GeM_IrregularClassifier(nn.Module):
    #only for iliem
    def __init__(self, in_channels, num_classes=1, p_init=3.0):
        super().__init__()
        self.pool = MaskedGeMPool(p=p_init)
        # self.bn = nn.BatchNorm1d(in_channels) # not useful when accumulating gradients
        self.fc = nn.Linear(in_channels, num_classes)

    def forward(self, feats, mask):  # feats from your ResNet stage
        # when I'll add the colon, I will need to pool per segmentation and then fc for each and then concatenate
        z = self.pool(feats, mask)   # [B,C]
        # z = self.bn(z)
        return self.fc(z)            # [B,num_classes]


class GeM_levels_feature_maps_classifier(nn.Module):
    def __init__(self, levels_num, num_classes=1, p_init=3.0):
        super(GeM_levels_feature_maps_classifier, self).__init__()
        self.levels_num = levels_num
        self.in_channels = 32 if levels_num == 1 else 96 if levels_num == 2 else 224 if levels_num == 3 else 480 if levels_num == 4 else 800 if levels_num == 5 else 1120
        self.pools = nn.ModuleList([MaskedGeMPool(p=p_init) for _ in range(levels_num)])
        self.all_pool_specs = [
            None,
            ((1, 2, 2), (1, 2, 2)),
            ((1, 4, 4), (1, 4, 4)),
            ((2, 8, 8), (2, 8, 8)),
            ((4, 16, 16), (4, 16, 16)),
            ((4, 32, 32), (4, 32, 32)),
            ((8, 32, 32), (8, 32, 32)),
        ]
        self.pool_specs = self.all_pool_specs[:levels_num]
        self.fc = nn.Linear(self.in_channels, num_classes)

    def _make_masks(self, seg):
        seg = seg.float()
        masks = []

        for spec in self.pool_specs:
            if spec is None:
                masks.append(seg)
            else:
                kernel_size, stride = spec
                masks.append(F.max_pool3d(seg, kernel_size=kernel_size, stride=stride))

        return masks

    def forward(self, featuremaps, seg):  # feats from your ResNet stage
        featuremaps = featuremaps[:self.levels_num]
        masks = self._make_masks(seg)

        pooled = [
            pool(fmap, mask)
            for pool, fmap, mask in zip(self.pools, featuremaps, masks)
        ]

        z = torch.cat(pooled, dim=1)
        classification = self.fc(z)
        return classification   # [B,num_classes]


class AttentionMultiHeadClassifier(nn.Module):
    def __init__(self, num_classes=8, seq_len=25, token_dim=64, attn_heads=2, dropout=0.3): #new split
        super().__init__()

        assert seq_len * token_dim == 1600

        self.seq_len = seq_len
        self.token_dim = token_dim
        self.num_class = num_classes

        # 8 class-specific query vectors - --- new
        self.class_queries = nn.Parameter(
            torch.randn(1, num_classes, token_dim)
        )

        self.attn = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=attn_heads,
            batch_first=True,
            dropout=dropout
        )

        self.norm = nn.LayerNorm(token_dim)

        self.class_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(token_dim, 1),
            )
            for _ in range(num_classes)
        ])

    def forward(self, x):
        # x: [B, 1600]
        x = x.view(x.size(0), self.seq_len, self.token_dim)
        # x: [B, 100, 16]

        # new--------
        # B = x.size(0)
        # queries = self.class_queries.expand(B, -1, -1)
        # queries: [B, 8, 16]
        # -------------

        attn_out, attn_weights = self.attn(x, x, x)
        # attn_out, attn_weights = self.attn(
        #     query=queries,
        #     key=x,
        #     value=x
        # )
        x = self.norm(x + attn_out)

        # new ----------
        # logits = torch.cat([
        #     head(attn_out[:, i, :])
        #     for i, head in enumerate(self.class_heads)
        # ], dim=1)
        # new ----------------

        # pool sequence into one vector
        x = x.mean(dim=1)
        # x: [B, 16]


        logits = torch.cat([head(x) for head in self.class_heads], dim=1)
        # logits: [B, 8]

        return logits

class FeatureAttentionClassifier(nn.Module):
    def __init__(self, input_dim=800, embed_dim=128, token_dim=32,
                 num_heads=2, hidden_dim=256, num_classes=8, dropout= 0.3):
        super().__init__()

        self.downsample1 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )

        self.downsample2 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )

        # Turn each scalar feature into a token embedding
        self.feature_embed = nn.Linear(1, token_dim)

        self.attention = nn.MultiheadAttention(
            embed_dim=token_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout= dropout
        )

        self.mlp = nn.Sequential(
            nn.Linear(2 * embed_dim * token_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x1, x2):
        # x1, x2: [B, 800]

        z1 = self.downsample1(x1)  # [B, D]
        z2 = self.downsample2(x2)  # [B, D]

        z = torch.cat([z1, z2], dim=1)  # [B, 2D]

        tokens = z.unsqueeze(-1)        # [B, 2D, 1]
        tokens = self.feature_embed(tokens)  # [B, 2D, token_dim]

        attended, attn_weights = self.attention(tokens, tokens, tokens)
        # attended: [B, 2D, token_dim]
        # attn_weights: [B, 2D, 2D]

        fused = attended.reshape(attended.size(0), -1)
        # [B, 2D * token_dim]

        logits = self.mlp(fused)  # [B, 8]

        return logits