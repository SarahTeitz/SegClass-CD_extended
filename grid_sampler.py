# this is to test sampling from a grid of a segmentation mask (and sampling uniformly from it):

# imports:
import torch
import torch.nn.functional as F
import torch.nn as nn
from scipy.ndimage import distance_transform_edt
import numpy as np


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



# adding other types of samplers:

# masked GeM:
class MaskedGeMPool(nn.Module):
    def __init__(self, p=3.0, eps=1e-6, num_channels=1): # need to add in the channels
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p))) # turn this off while switching to channels based
        # self.p = nn.Parameter(torch.full((num_channels,), float(p))) # [C]
        self.eps = eps

    def forward(self, feats, mask):  # feats: [B,C,D,H,W], mask: [B,D,H,W]
        mask = mask.clamp(0, 1)

        denom = mask.sum(dim=(2,3,4), keepdim=True).clamp_min(self.eps)
        p = torch.clamp(self.p, 1e-3, 10.0)
        # p = p.view(1, -1, 1, 1, 1)  # -> [1,C,1,1,1] for broadcasting
        x = F.relu(feats).clamp_min(1e-6).pow(p)
        x = (x * mask).sum(dim=(2,3,4), keepdim=True) / denom
        x = x.clamp_min(1e-6).pow(1.0 / p)
        return x.squeeze(-1).squeeze(-1).squeeze(-1)  # [B,C]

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

class GeM_multiple_feature_maps_classifier(nn.Module):
    def __init__(self, in_channels, num_classes=1, p_init=3.0):
        super(GeM_multiple_feature_maps_classifier, self).__init__()
        self.pool1 = MaskedGeMPool(p=p_init, num_channels=32)
        self.pool2 = MaskedGeMPool(p=p_init, num_channels=64)
        self.pool3 = MaskedGeMPool(p=p_init, num_channels=128)
        self.pool4 = MaskedGeMPool(p=p_init, num_channels=256)
        self.pool5 = MaskedGeMPool(p=p_init, num_channels=320)
        # self.bn = nn.BatchNorm1d(in_channels) # not useful when accumulating gradients
        self.fc = nn.Linear(in_channels, num_classes)

        self.single_classification = nn.Sequential(nn.Linear(in_channels, 256), # joint head for all classes
                                                   nn.ReLU(),
                                                   nn.Dropout(p=0.2),
                                                   nn.Linear(256, 64),
                                                   nn.ReLU(),
                                                   nn.Dropout(p=0.2),
                                                   nn.Linear(64,num_classes))

        self.classification_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(in_channels, 256),
                            nn.ReLU(),
                            nn.Dropout(p=0.2),
                            nn.Linear(256, 1),
                            # nn.Linear(256, 128),
                            # nn.ReLU(),
                            # nn.Dropout(p=0.2),
                            # nn.Linear(128, 1)
                # nn.Linear(in_channels, 1)
            )
            for _ in range(num_classes)
        ])


    def forward(self, featuremap1, mask1, featuremap2, mask2, featuremap3, mask3, featuremap4, mask4, featuremap5, mask5):  # feats from your ResNet stage
        # when I'll add the colon, I will need to pool per segmentation and then fc for each and then concatenate
        z_1 = self.pool1(featuremap1, mask1)  # [B,C]
        z_2 = self.pool2(featuremap2, mask2)
        z_3 = self.pool3(featuremap3, mask3)
        z_4 = self.pool4(featuremap4, mask4)
        z_5 = self.pool5(featuremap5, mask5)
        z = torch.cat((z_1, z_2, z_3, z_4, z_5), dim=1)
        # classification = self.fc(z)
        classification = torch.cat([head(z) for head in self.classification_heads], dim=1)
        return classification #self.classification_heads(z)  # [B,num_classes]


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

class multiple_featuremaps_GEM_classification(nn.Module):
    def __init__(self, in_channels, label_num):
        super(multiple_featuremaps_GEM_classification, self).__init__()
        self.GEM_head = GeM_multiple_feature_maps_classifier(in_channels, num_classes=label_num)
    def forward(self, featuremap1, featuremap2, featuremap3, featuremap4, featuremap5, seg):
        downsampled_seg2 = F.max_pool3d(seg.float(), kernel_size=(1, 2, 2), stride=(1, 2, 2))
        downsampled_seg3 = F.max_pool3d(seg.float(), kernel_size=(1, 4, 4), stride=(1, 4, 4))
        downsampled_seg4 = F.max_pool3d(seg.float(), kernel_size=(2, 8, 8), stride=(2, 8, 8))
        downsampled_seg5 = F.max_pool3d(seg.float(), kernel_size=(4, 16, 16), stride=(4, 16, 16))
        # downsampled_seg6 = F.max_pool3d(seg.float(), kernel_size=(4, 32, 32), stride=(4, 32, 32))
        # downsampled_seg7 = F.max_pool3d(seg.float(), kernel_size=(8, 32, 32), stride=(8, 32, 32))
        classification = self.GEM_head(featuremap1, seg, featuremap2,downsampled_seg2, featuremap3, downsampled_seg3, featuremap4, downsampled_seg4, featuremap5, downsampled_seg5)
        return classification


class t1_t2_GEM_head(nn.Module):
    def __init__(self, in_channels, label_num, if_modality):
        super(t1_t2_GEM_head, self).__init__()
        self.GEM_head = t1_t2_GEM_classifier(in_channels, num_classes=label_num, if_modality = if_modality) # switch to T1_T2_divided_classification when necessary - some labels are contrast dependant
        # self.GEM_head_divided = T1_T2_divided_classification(in_channels)
    def forward(self, seg, t1_1, t1_2, t1_3,t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5):
        downsampled_seg2 = F.max_pool3d(seg.float(), kernel_size=(1, 2, 2), stride=(1, 2, 2))
        downsampled_seg3 = F.max_pool3d(seg.float(), kernel_size=(1, 4, 4), stride=(1, 4, 4))
        downsampled_seg4 = F.max_pool3d(seg.float(), kernel_size=(2, 8, 8), stride=(2, 8, 8))
        downsampled_seg5 = F.max_pool3d(seg.float(), kernel_size=(4, 16, 16), stride=(4, 16, 16))
        classification = self.GEM_head(seg, downsampled_seg2,downsampled_seg3,downsampled_seg4,downsampled_seg5,
                                       t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
        return classification


class t1_t2_GEM_classifier(nn.Module):
    def __init__(self, in_channels, num_classes=1, p_init=3.0, if_modality = False):
        super(t1_t2_GEM_classifier, self).__init__()
        self.if_modality = if_modality
        self.t1pool1 = MaskedGeMPool(p=p_init)
        self.t1pool2 = MaskedGeMPool(p=p_init)
        self.t1pool3 = MaskedGeMPool(p=p_init)
        self.t1pool4 = MaskedGeMPool(p=p_init)
        self.t1pool5 = MaskedGeMPool(p=p_init)
        self.t2pool1 = MaskedGeMPool(p=p_init)
        self.t2pool2 = MaskedGeMPool(p=p_init)
        self.t2pool3 = MaskedGeMPool(p=p_init)
        self.t2pool4 = MaskedGeMPool(p=p_init)
        self.t2pool5 = MaskedGeMPool(p=p_init)
        self.fc = nn.Linear(in_channels, num_classes)
        self.a = nn.Parameter(torch.rand(num_classes))

        self.learned_classification = LearnedModalityWeightedClassifier(in_channels, 256, num_classes) #learned modality

        # self.RealAttentionClassification = AttentionMultiHeadClassifier(num_classes=num_classes)

        self.modality_atten = TwoModalAttentionClassifier(input_dim= in_channels//2, num_classes=num_classes)
        self.feature_atten = FeatureAttentionClassifier(input_dim= in_channels//2, num_classes=num_classes)

        self.classification_heads = nn.ModuleList([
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
              nn.Sequential(                # two layers
                  nn.Dropout(p=0.2),
                  nn.Linear(in_channels, 512),
                  nn.ReLU(),
                  nn.Dropout(p=0.2),
                  nn.Linear(512, 1),
                  )
            for _ in range(num_classes)
        ])

    def forward(self,  mask1, mask2, mask3,  mask4, mask5, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5):  # feats from your ResNet stage
        # when I'll add the colon, I will need to pool per segmentation and then fc for each and then concatenate
        z_1 = self.t1pool1(t1_1, mask1)  # [B,C]
        z_2 = self.t1pool2(t1_2, mask2)
        z_3 = self.t1pool3(t1_3, mask3)
        z_4 = self.t1pool4(t1_4, mask4)
        z_5 = self.t1pool5(t1_5, mask5)
        z_6 = self.t2pool1(t2_1, mask1)  # [B,C]
        z_7 = self.t2pool2(t2_2, mask2)
        z_8 = self.t2pool3(t2_3, mask3)
        z_9 = self.t2pool4(t2_4, mask4)
        z_10 = self.t2pool5(t2_5, mask5)
        z_t1 = torch.cat((z_1, z_2, z_3, z_4, z_5), dim=1)
        z_t2 = torch.cat((z_6, z_7, z_8, z_9, z_10 ), dim=1)
        #-----------------
        # z = torch.cat((z_1, z_2, z_3, z_4, z_5, z_6, z_7, z_8, z_9, z_10 ), dim=1) #- prior to modality weighting
        # classification = torch.cat([head(z) for head in self.classification_heads], dim=1) #- prior to modality weighting
        #------------------
        # linear classification:
        # outputs = []
        # for i, head in enumerate(self.classification_heads):
        #     a_i = torch.sigmoid(self.a[i])
        #     z_i = torch.cat(((1 - a_i) * z_t1, a_i * z_t2),dim=1)
        #     outputs.append(head(z_i))
        # classification = torch.cat(outputs, dim=1)
        #-----------------
        # Learned modality weighting:
        # classification = self.learned_classification(z_t1, z_t2)
        # first attention weighting - on the features, not between T1 and T2:
        # classification= self.RealAttentionClassification(torch.cat((z_t1,z_t2), dim=1))
        #-----------------------------------------------
        # modality attention:
        if self.if_modality:
            classification = self.modality_atten(z_t1, z_t2)
        else:
            classification = self.feature_atten(z_t1, z_t2)

        return classification #self.classification_heads(z)  # [B,num_classes]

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

class LearnedModalityWeightedClassifier(nn.Module):
    def __init__(self, channels_num, d_model, num_classes):
        super().__init__()

        self.proj1 = nn.Linear(channels_num//2, d_model)
        self.proj2 = nn.Linear(channels_num//2, d_model)

        # attention score per modality
        self.modality_attn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, num_classes) # used to be 1
        )

        self.classification_heads = nn.ModuleList([
            nn.Linear(d_model, 1)
            for _ in range(num_classes)
        ])

    def forward(self, x1, x2):

        h1 = self.proj1(x1)  # [B, D]
        h2 = self.proj2(x2)  # [B, D]

        H = torch.stack([h1, h2], dim=1)  # [B, 2, D]

        scores = self.modality_attn(H)   # [B, 2, 1] -> [B,2,C] in newer version
        weights = torch.softmax(scores, dim=1)

        # z = (weights * H).sum(dim=1)      # [B, D]
        #
        # outputs = [
        #     head(z)
        #     for head in self.classification_heads
        # ]

        Z = torch.einsum("bmd,bmc->bcd", H, weights)  # [B, C, D]

        outputs = [
            head(Z[:, c, :])  # [B, D] -> [B, 1]
            for c, head in enumerate(self.classification_heads)
        ]
        return torch.cat(outputs, dim=1)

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


'''
what we want to do:
1. lower dimensions of T1 and T2 PFMs.
2. attention between them
3. fully connected to classify
'''
import torch
import torch.nn as nn

class TwoModalAttentionClassifier(nn.Module):
    def __init__(self, input_dim=800, embed_dim=128, num_heads=2, hidden_dim=256, num_classes=8, dropout = 0.3): #embed was 128
        super().__init__()

        self.downsample1 = nn.Sequential(
            # nn.Dropout(dropout), #added
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )

        self.downsample2 = nn.Sequential(
            # nn.Dropout(dropout), #added
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.LayerNorm(embed_dim)
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
        )

        self.mlp = nn.Sequential(
            # nn.Linear(2 * embed_dim, hidden_dim),
            # nn.ReLU(),
            # nn.Dropout(0.2),
            nn.Linear(2*embed_dim, num_classes) #shorten it to avoid overfitting
        )

    def forward(self, x1, x2):
        # x1, x2: [B, 800]

        z1 = self.downsample1(x1)  # [B, D]
        z2 = self.downsample2(x2)  # [B, D]

        z = torch.stack([z1, z2], dim=1)  # [B, 2, D]

        attended, attn_weights = self.attention(z, z, z)
        # attended: [B, 2, D]

        fused = attended.reshape(attended.size(0), -1)  # [B, 2D]

        logits = self.mlp(fused)  # [B, 8]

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