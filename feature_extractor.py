# feature extractors: currently have nnUnet and DINOv3

# imports:
import torch
from torch import nn
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
# from argusdata4.amity.Dev.AY_MAE.models.py import MaskedAutoencoderViT_3D_Adapted as MAE3D
import importlib
from pathlib import Path

################# nnUNet ########################
def get_pretrained_nnunet(model_path="path_to_pretrained_nnunet", frozen_decoder = True):
    """
    Load a pretrained nnU-Net model and extract only the encoder-decoder weights.
    """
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

    for head_name in ("seg_layers", "final_conv", "segmentation_head"):
        if hasattr(model, head_name):
            setattr(model, head_name, nn.Identity())
            break

    class EncoderDecoder(nn.Module):
        def __init__(self, net):
            super().__init__()
            # in nnUNet v2, the top‐level network has exactly these two submodules:
            self.encoder = net.encoder
            self.decoder = net.decoder

            for param in self.encoder.parameters():
                param.requires_grad = False

            if frozen_decoder:
                for param in self.decoder.parameters():
                    param.requires_grad = False

                # unfreeze last layer (child) only
                # for p in list(self.decoder.children())[-1].parameters():
                #     p.requires_grad_(True)
                for p in self.decoder.stages[-1].parameters():
                    p.requires_grad_(True)

            else:
                for param in self.decoder.stages.parameters():
                    param.requires_grad = True

        def forward(self, x):
            # `encoder` returns a list of feature maps at each stage
            feats = self.encoder(x)
            # `decoder` knows how to take that list and do its skip‐connected upsampling
            out = self.decoder(feats)
            return out
    #
    # encoder = model.encoder
    # decoder = model.decoder

    return EncoderDecoder(model)

def hook_(module, inp, out):
    # inp is a tuple of inputs; for Conv3d it's always (x,)
    module.post = out # DO NOT HAVE DETACH!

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

class nnUnet_feature_maps_multiple(nn.Module):
    '''
    purpose: to extract the feature maps right before the 1x1x1 convolution in nnUNet. the second to last section of the
    decoder should give 32 feature maps in the size of the original output
    '''

    def __init__(self,model_path="path_to_pretrained_nnunet", frozen_decoder = True):
        super().__init__()
        self.encoder_decoder = get_pretrained_nnunet(model_path, frozen_decoder)

    def forward(self, image):

        hook_handle1 = self.encoder_decoder.decoder.stages[-1].register_forward_hook(hook_)
        hook_handle2 = self.encoder_decoder.decoder.stages[-2].register_forward_hook(hook_)
        hook_handle3 = self.encoder_decoder.decoder.stages[-3].register_forward_hook(hook_)
        hook_handle4 = self.encoder_decoder.decoder.stages[-4].register_forward_hook(hook_)
        hook_handle5 = self.encoder_decoder.decoder.stages[-5].register_forward_hook(hook_)
        # hook_handle6 = self.encoder_decoder.decoder.stages[-6].register_forward_hook(hook_)
        # hook_handle7 = self.encoder_decoder.decoder.stages[-7].register_forward_hook(hook_)
        _ = self.encoder_decoder(image)
        feature_maps1 = self.encoder_decoder.decoder.stages[-1].post
        feature_maps2 = self.encoder_decoder.decoder.stages[-2].post
        feature_maps3 = self.encoder_decoder.decoder.stages[-3].post
        feature_maps4 = self.encoder_decoder.decoder.stages[-4].post
        feature_maps5 = self.encoder_decoder.decoder.stages[-5].post
        # feature_maps6 = self.encoder_decoder.decoder.stages[-6].post
        # feature_maps7 = self.encoder_decoder.decoder.stages[-7].post
        hook_handle1.remove()
        hook_handle2.remove()
        hook_handle3.remove()
        hook_handle4.remove()
        hook_handle5.remove()
        # hook_handle6.remove()
        # hook_handle7.remove()
        return feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5


################## DINOv3 #################################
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

############# MAE ##############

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

