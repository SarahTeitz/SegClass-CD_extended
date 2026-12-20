# feature extractors: currently have nnUnet and DINOv3

# imports:
import torch
from torch import nn
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import torchvision.models as models
import timm
from monai.networks.nets import resnet34, ViT
#from argusdata4.amity.Dev.AY_MAE.models.py import MaskedAutoencoderViT_3D_Adapted as MAE3D
import torch.nn.functional as F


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

                # unfreeze decoder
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

    return EncoderDecoder(model)

def hook_(module, inp, out):
    # inp is a tuple of inputs; for Conv3d it's always (x,)
    module.post = out # DO NOT HAVE DETACH!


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
        hook_handle6 = self.encoder_decoder.decoder.stages[-6].register_forward_hook(hook_)

        _ = self.encoder_decoder(image)
        feature_maps1 = self.encoder_decoder.decoder.stages[-1].post
        feature_maps2 = self.encoder_decoder.decoder.stages[-2].post
        feature_maps3 = self.encoder_decoder.decoder.stages[-3].post
        feature_maps4 = self.encoder_decoder.decoder.stages[-4].post
        feature_maps5 = self.encoder_decoder.decoder.stages[-5].post
        feature_maps6 = self.encoder_decoder.decoder.stages[-6].post

        hook_handle1.remove()
        hook_handle2.remove()
        hook_handle3.remove()
        hook_handle4.remove()
        hook_handle5.remove()
        hook_handle6.remove()

        # Remove persistent references from the modules. - added to try to deal with memory leakage problems
        for stage in self.encoder_decoder.decoder.stages[-6:]:
            del stage.post

        return feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6


class ResNet3DBackbone(nn.Module):
    def __init__(self, in_channels=1):
        super().__init__()

        self.resnet = resnet34(
            spatial_dims=3,
            n_input_channels=in_channels,
            num_classes=1,
            pretrained=True, # this is where you determine if it is pretrained or not
            feed_forward = False,
            shortcut_type = "A",  # required for MedicalNet resnet34
            bias_downsample = True,  # required for MedicalNet resnet34
        ) # resnet34 and resnet18 have  960 channels, resnet50 has 2048. images are downsampled to 1/4, 1/8,1/16,1/32

    def forward(self, x):
        # x: [B, C, D, H, W]

        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.act(x)

        if not self.resnet.no_max_pool:
            x = self.resnet.maxpool(x)

        x1 = self.resnet.layer1(x)
        x2 = self.resnet.layer2(x1)
        x3 = self.resnet.layer3(x2)
        x4 = self.resnet.layer4(x3)

        return [x1, x2, x3, x4]

class ViT3DBackbone(nn.Module):
    def __init__(
        self,
        in_channels=1,
        img_size=(48, 400, 400),
        # img_size=(96, 192, 192),
        patch_size=(16, 16, 16),
        hidden_size=384,
    ):
        super().__init__()

        self.img_size = img_size
        self.patch_size = patch_size

        self.grid_size = tuple(
            i // p for i, p in zip(img_size, patch_size)
        )

        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            mlp_dim=3072,
            num_layers=12,
            num_heads=12,
            classification=False,
            spatial_dims=3,
        )

        # Hidden states to extract: blocks 3, 6, 9, 12
        self.feature_levels = [2, 5, 8, 11]
        # self.feature_levels = [11]
    def reshape_tokens(self, x):
        """
        Convert:[B, N, C] to: [B, C, D, H, W]
        """
        B, N, C = x.shape
        D, H, W = self.grid_size
        x = x.transpose(1, 2)
        x = x.reshape(B, C, D, H, W)
        return x

    def forward(self, x):
        _, hidden_states = self.vit(x)
        feature_maps = []
        for level in self.feature_levels:
            feature = hidden_states[level]
            feature = self.reshape_tokens(feature)
            feature_maps.append(feature)
        return feature_maps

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
            p.requires_grad_(True) # used to be false
        # unfreeze the last part:
        # for p in self.MAE.norm.parameters():
        #     p.requires_grad_(True)
        # for p in self.MAE.blocks[-1].parameters():
        #     p.requires_grad_(True)

    def forward(self, imgs):
        # get results from only the decoder:
        latent, _, ids_restore, _, _, _= self.MAE.forward_encoder(imgs, mask_ratio=0.0)
        feature_patches = latent[:, 1:, :]  # [B, L, E]

        return feature_patches, ids_restore, self.patch_size


class MAE_multilevel_backbone(nn.Module):
    """
    Loads the MAE checkpoint and extracts intermediate block outputs,
    exactly like nnUnet_feature_maps_multiple but for the transformer blocks.

    feature_levels: block indices to tap, e.g. [3, 7, 11, 15] for 4 levels
                    from a 16-block encoder. Returned in that order (shallow→deep).
    Each output: [B, embed_dim, hG, wG, dG]  — same spatial grid, increasing depth.
    """

    def __init__(
        self,
        feature_levels: list = None,    # e.g. [3, 7, 11, 15]
        freeze_encoder: bool = False,
    ):
        super().__init__()

        module_path = "/tcmldrive/users/sarah.teitz/"
        CHECKPOINT_PATH = (
            "/tcmldrive/users/sarah.teitz/AY_MAE/runs/mae3d_12271/"
            "20251110_194841_bs32_lr0.001_mask0.9_mse/checkpoints/best.pth"
        )
        self.roi_size   = (368, 30, 448)
        self.patch_size = (23, 2, 28)
        self.grid_size  = tuple(i // p for i, p in zip(self.roi_size, self.patch_size))

        model_cfg = dict(
            embed_dim=768, depth=16, num_heads=16,
            decoder_embed_dim=384, decoder_depth=4, decoder_num_heads=16,
            mlp_ratio=4.0, norm_pix_loss=True,
        )
        self.mae = build_MAE_model(
            self.roi_size, self.patch_size, module_path, model_cfg,
            device="cpu",    # moved to correct device by the outer model
        )
        new_state = load_state(CHECKPOINT_PATH, device="cpu")
        self.mae.load_state_dict(new_state, strict=False)

        num_blocks = len(self.mae.blocks)
        if feature_levels is None:
            # default: evenly-spaced 4 levels for a 16-block encoder → [3,7,11,15]
            step = num_blocks // 4
            self.feature_levels = [step - 1 + i * step for i in range(4)]
        else:
            assert all(0 <= l < num_blocks for l in feature_levels), \
                f"All levels must be in [0, {num_blocks-1}]"
            self.feature_levels = sorted(feature_levels)

        self.embed_dim = self.mae.norm.normalized_shape[0]

        if freeze_encoder:
            for p in self.mae.parameters():
                p.requires_grad_(False)

        # Unfreeze specific blocks by index
        blocks_to_unfreeze = [3, 7, 11, 15] # the final blocks before feature maps
        for idx in blocks_to_unfreeze:
            for p in self.mae.blocks[idx].parameters():
                p.requires_grad_(True)
        for p in self.mae.norm.parameters():
            p.requires_grad_(True)

    def _tokens_to_spatial(self, tokens):
        """[B, L, E] → [B, E, hG, wG, dG]"""
        B, L, E = tokens.shape
        hG, wG, dG = self.grid_size
        return tokens.transpose(1, 2).reshape(B, E, hG, wG, dG)

    def forward(self, x):
        B, C, H, W, D = x.shape
        device = x.device

        # 1. Pad + patch embed
        pad, _, grid = self.mae._compute_grid_and_pad(H, W, D, self.mae.patch_size)
        x_pad = F.pad(x, pad, mode="constant", value=0.0) if any(pad) else x
        tokens = self.mae.patch_embed(x_pad)              # [B, L, E]

        # 2. CLS token + positional embedding
        pe  = self.mae._build_pos_embed(
            self.embed_dim, grid, device=device, dtype=tokens.dtype
        )
        cls = self.mae.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + pe     # [B, 1+L, E]

        # 3. Run blocks, tap at requested levels
        feature_maps = []
        for i, block in enumerate(self.mae.blocks):
            tokens = block(tokens)
            if i in self.feature_levels:
                patch_tokens = self.mae.norm(tokens[:, 1:, :])   # drop CLS, normalise
                feature_maps.append(self._tokens_to_spatial(patch_tokens))

        return feature_maps   # list of [B, E, hG, wG, dG], shallow → deep
