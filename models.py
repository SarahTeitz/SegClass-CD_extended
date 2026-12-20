# imports:
import torch
from torch import nn
from GeM_Classifier import multiple_featuremaps_GEM_classification, t1_t2_GEM_head, t1_t2_GEM_classifier, down_sampling_seg, t1_t2_GEM_dilation_head, t1_t2_Res_classifier, down_sampling_resnet, seg_to_patch_mask
from feature_extractor import  nnUnet_feature_maps_multiple, ResNet3DBackbone, ViT3DBackbone, MAE_multilevel_backbone

from seg_trainer import get_class2_segmentation_head, Full_level_seg_head, Learn_lvl_seg_masks, T2_segment, LearnableHardDilation

class GEM_multiple_classification(nn.Module):
    # single contrast model
    def __init__(self, nnunet_pathway, frozen_decoder, in_channels,label_num ):
        super(GEM_multiple_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)
        self.GEM_head = multiple_featuremaps_GEM_classification(in_channels, label_num)

    def forward(self, img, seg):
        feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6 = self.nnunet_feature_maps(img)
        classification = self.GEM_head(feature_maps1, feature_maps2, feature_maps3,feature_maps4,feature_maps5, seg)
        return classification, feature_maps1

class GEM_multiple_T1_T2_classification(nn.Module):
    #multi-contrast model
    def __init__(self, nnunet_pathway_t2, nnunet_pathway_t1, frozen_decoder, in_channels,label_num, modality_type, pool_type):
        super(GEM_multiple_T1_T2_classification, self).__init__()
        self.nnunet_feature_maps1 = nnUnet_feature_maps_multiple(nnunet_pathway_t1, frozen_decoder)
        self.nnunet_feature_maps2 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.GEM_head = t1_t2_GEM_head(in_channels, label_num, modality_type, pool_type)

    def forward(self, t1, t2, seg):
        t1_1, t1_2, t1_3, t1_4, t1_5, t1_6 = self.nnunet_feature_maps1(t1)
        t2_1,t2_2, t2_3, t2_4, t2_5, t2_6 = self.nnunet_feature_maps2(t2)
        classification = self.GEM_head(seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1,t2_2, t2_3, t2_4, t2_5)
        return classification, t1_1

class ResNet_classification(nn.Module):
    # pretrained or not - depends on ResNet3DBackbone from feature_extractor.py - if pretrained=True or False
    def __init__(self, in_channels, label_num, modality_type):
        super(ResNet_classification, self).__init__()

        self.ResT1 = ResNet3DBackbone()
        self.ResT2 = ResNet3DBackbone()
        self.GEM_head = t1_t2_Res_classifier(in_channels, label_num, modality_type=modality_type) #

    def forward(self, t1, t2, seg):
        t1_features = self.ResT1(t1)
        t2_features = self.ResT2(t2)
        downsample_seg = down_sampling_resnet(seg, t1_features)
        classification = self.GEM_head(downsample_seg, t1_features, t2_features)
        return classification, t1

class ViT_classification(nn.Module):
    # all layers are trained - there is no pretraining. starting with resnet 34
    def __init__(self, in_channels, label_num, modality_type):
        super(ViT_classification, self).__init__()
        self.ViTT1 = ViT3DBackbone()
        self.ViTT2 = ViT3DBackbone()
        self.GEM_head = t1_t2_Res_classifier(in_channels, label_num, modality_type=modality_type)

    def forward(self, t1, t2, seg):
        t1_features = self.ViTT1(t1)
        t2_features = self.ViTT2(t2)
        downsample_seg = down_sampling_resnet(seg, t1_features) # needs patchification, but not the end of the world
        classification = self.GEM_head(downsample_seg, t1_features, t2_features)
        return classification, t1


class MAE_classification(nn.Module):
    """
    MAE encoder with multi-level feature extraction for classification.
    Drop-in replacement for ViT_classification / ResNet_classification.

    Uses the same t1_t2_Res_classifier GEM head as ResNet/ViT models,
    since all feature maps share the same spatial grid (hG, wG, dG)
    and channel dim (embed_dim=768).

    feature_levels: which transformer blocks to tap.
                    4 levels → [3, 7, 11, 15]
                    5 levels → [2, 5, 8, 11, 15]  (last one always deepest)
    """

    def __init__(
        self,
        in_channels:     int,
        label_num:       int,
        modality_type:   str,
        feature_levels:  list = None,    # None → default 4 levels
        freeze_encoder:  bool = False,
    ):
        super().__init__()

        self.MAE_T1 = MAE_multilevel_backbone(
            feature_levels=feature_levels,
            freeze_encoder=freeze_encoder,
        )
        self.MAE_T2 = MAE_multilevel_backbone( # same encoder as T1
            feature_levels=feature_levels,
            freeze_encoder=freeze_encoder,
        )

        # t1_t2_Res_classifier already accepts a list of feature maps
        # per modality — same interface as ResNet_classification
        self.GEM_head = t1_t2_Res_classifier(
            in_channels, label_num, modality_type=modality_type
        )

    def forward(self, t1, t2, seg):
        t1_features = self.MAE_T1(t1)   # list of [B, 768, hG, wG, dG]
        t2_features = self.MAE_T2(t2)

        patch_mask = seg_to_patch_mask(seg, patch_size=(23, 2, 28))
        # print(f"seg input shape: {seg.shape}")
        # print(f"downsample_seg shape: {downsample_seg.shape}")
        # print(f"t1_features[0] shape: {len(t1_features)}")
        num_levels = len(t1_features)
        downsample_seg = [patch_mask] * num_levels

        classification = self.GEM_head(downsample_seg, t1_features, t2_features)
        return classification, t1