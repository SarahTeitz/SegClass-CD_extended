# we want better segmentations for our model.
# things that we should think about - difference between mural and extramural segmentations.
# the fact that we need to change the utilities - bigger images, keep the segmentation the same?
# we will need a per-class segment that isn't partial to a specific prevelent classifcation

# imports:
import torch
from torch import nn
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from feature_extractor import  nnUnet_feature_maps_multiple

def get_segmentation_map(model_path="path_to_pretrained_nnunet"):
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

    old_head = model.decoder.seg_layers[-1]

    new_head = nn.Conv3d(
        in_channels=old_head.in_channels,
        out_channels=1,
        kernel_size=old_head.kernel_size,
        stride=old_head.stride,
        padding=old_head.padding,
        bias=old_head.bias is not None,
    )

    with torch.no_grad():
        new_head.weight.copy_(old_head.weight[2:3])  # class 2 weights
        if old_head.bias is not None:
            new_head.bias.copy_(old_head.bias[2:3])

    model.decoder.seg_layers[-1] = new_head

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    # Fine-tune final segmentation layer/head
    if hasattr(model.decoder, "seg_layers"):
        for p in model.decoder.seg_layers[-1].parameters():
            p.requires_grad = True

    class SegmentationModel(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x, return_mask=False):
            logits = self.net(x)

            # nnU-Net may return deep-supervision outputs during training
            if isinstance(logits, (list, tuple)):
                logits = logits[0]

            if return_mask:
                # Multi-class segmentation mask
                return torch.argmax(logits, dim=1)

            return logits

    return SegmentationModel(model)

def get_class2_segmentation_head(model_path):
    """
    Load a pretrained nnU-Net and return only a trainable 1-channel
    segmentation head initialized from class 2 of the final decoder seg layer.
    """

    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
    )

    predictor.initialize_from_trained_model_folder(
        model_path,
        use_folds=(0,)
    )

    model = predictor.network
    old_head = model.decoder.seg_layers[-1]

    new_head = nn.Conv3d(
        in_channels=old_head.in_channels,
        out_channels=1,
        kernel_size=old_head.kernel_size,
        stride=old_head.stride,
        padding=old_head.padding,
        dilation=old_head.dilation,
        groups=old_head.groups,
        bias=old_head.bias is not None,
    )

    with torch.no_grad():
        new_head.weight.copy_(old_head.weight[2:3])
        if old_head.bias is not None:
            new_head.bias.copy_(old_head.bias[2:3])

    for p in new_head.parameters():
        p.requires_grad = True

    return new_head

class SegHead3D(nn.Module):
    def __init__(self, in_channels, out_channels=1):
        super().__init__()
        self.head = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.head(x)



class T2_segment(nn.Module): # same thing as the one above - it intializes the feature maps
    def __init__(self, nnunet_pathway, frozen_decoder):
        super().__init__()
        self.segmentation_head = get_class2_segmentation_head(nnunet_pathway)
        self.featuremap_extractor = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)

        # Freeze the feature extractor
        for p in self.featuremap_extractor.parameters():
            p.requires_grad = False

    def forward(self, img):
        feature_maps,_, _, _, _, _ = self.featuremap_extractor(img)
        segmentation = self.segmentation_head(feature_maps)
        return segmentation

class Full_level_seg_head(nn.Module): # give this a better more discriptive name
    def __init__(self, model_path, class_idx=2):
        super().__init__()

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
        )

        predictor.initialize_from_trained_model_folder(
            model_path,
            use_folds=(0,)
        )

        model = predictor.network
        old_heads = model.decoder.seg_layers

        self.seg_heads = nn.ModuleList()

        for old_head in old_heads:
            new_head = nn.Conv3d(
                in_channels=old_head.in_channels,
                out_channels=1,
                kernel_size=old_head.kernel_size,
                stride=old_head.stride,
                padding=old_head.padding,
                dilation=old_head.dilation,
                groups=old_head.groups,
                bias=old_head.bias is not None,
            )

            with torch.no_grad():
                new_head.weight.copy_(old_head.weight[class_idx:class_idx + 1])

                if old_head.bias is not None:
                    new_head.bias.copy_(old_head.bias[class_idx:class_idx + 1])
            for p in new_head.parameters():
                p.requires_grad = True
            self.seg_heads.append(new_head)

    def forward(self, feature_maps):
        """
        feature_maps should be ordered the same way as nnU-Net decoder stages.
        """
        seg_outputs = []

        for fmap, head in zip(feature_maps, self.seg_heads):
            seg_outputs.append(head(fmap))

        return seg_outputs

class Learn_lvl_seg_masks(nn.Module): # what would be a better name? Learn_lvl_seg_masks
    def __init__(self, channels=(32, 64, 128, 256, 320)):
        super().__init__()

        self.mask_heads = nn.ModuleList([
            nn.Conv3d(c, 1, kernel_size=1)
            for c in channels
        ])

    def forward(self, t2_features):
        masks = []

        for fmap, head in zip(t2_features, self.mask_heads):
            logits = head(fmap)              # [B, 1, D, H, W]
            soft_mask = torch.sigmoid(logits)
            masks.append(soft_mask)

        return masks