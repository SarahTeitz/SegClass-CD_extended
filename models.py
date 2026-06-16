# imports:
import torch
from torch import nn
import torch.nn.functional as F
from grid_sampler import ROI_grid_sampler, GeM_IrregularClassifier, MAE_encoder_classification_head, nnUnet_bottleneck_classification_head, multiple_featuremaps_GEM_classification, t1_t2_GEM_head, GeM_levels_feature_maps_classifier
from feature_extractor import DINOv3VolumeFeatureExtractor, nnUnet_feature_maps, MAE_feature_extractor, MAE_encoder, nnUnet_bottleneck, nnUnet_feature_maps_multiple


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

# class DeformableRoIPoolingWithMask3D(nn.Module):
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
        self.nnUnet_encoder = nnUnet_bottleneck(model_path= nnunet_path)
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

class GEM_multiple_classification(nn.Module):
    def __init__(self, nnunet_pathway, frozen_decoder, in_channels,label_num ):
        super(GEM_multiple_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)
        self.GEM_head = multiple_featuremaps_GEM_classification(in_channels, label_num)

    def forward(self, img, seg):
        feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6 = self.nnunet_feature_maps(img)
        classification = self.GEM_head(feature_maps1, feature_maps2, feature_maps3,feature_maps4,feature_maps5, seg)
        return classification, feature_maps1

class GEM_levels_classification(nn.Module):
    def __init__(self, nnunet_pathway, frozen_decoder, levels_num, label_num ):
        super(GEM_levels_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)
        self.GEM_head = GeM_levels_feature_maps_classifier(levels_num, label_num)

    def forward(self, img, seg):
        feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6 = self.nnunet_feature_maps(img)
        classification = self.GEM_head([feature_maps1, feature_maps2, feature_maps3,feature_maps4, feature_maps5, feature_maps6], seg)
        return classification, feature_maps1

class GEM_multiple_T1_T2_classification(nn.Module):
    def __init__(self, nnunet_pathway_t2, nnunet_pathway_t1, frozen_decoder, in_channels,label_num, if_modality):
        super(GEM_multiple_T1_T2_classification, self).__init__()
        self.nnunet_feature_maps1 = nnUnet_feature_maps_multiple(nnunet_pathway_t1, frozen_decoder)
        self.nnunet_feature_maps2 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.GEM_head = t1_t2_GEM_head(in_channels, label_num, if_modality=if_modality)
        # self.GEM_head = T1_T2_divided_classification(in_channels, label_num)

    def forward(self, t1, t2, seg):
        t1_1, t1_2, t1_3, t1_4, t1_5, t1_6 = self.nnunet_feature_maps1(t1)
        t2_1,t2_2, t2_3, t2_4, t2_5, t2_6 = self.nnunet_feature_maps2(t2)
        classification = self.GEM_head(seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1,t2_2, t2_3, t2_4, t2_5)
        return classification, t1_1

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