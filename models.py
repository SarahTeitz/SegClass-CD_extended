# imports:
import torch
from torch import nn
import torch.nn.functional as F
from GeM_Classifier import multiple_featuremaps_GEM_classification, t1_t2_GEM_head, t1_t2_GEM_classifier, down_sampling_seg
from feature_extractor import  nnUnet_feature_maps_multiple
from seg_trainer import get_class2_segmentation_head, Full_level_seg_head, Learn_lvl_seg_masks

class GEM_multiple_classification(nn.Module):
    def __init__(self, nnunet_pathway, frozen_decoder, in_channels,label_num ):
        super(GEM_multiple_classification, self).__init__()
        self.nnunet_feature_maps = nnUnet_feature_maps_multiple(nnunet_pathway, frozen_decoder)
        self.GEM_head = multiple_featuremaps_GEM_classification(in_channels, label_num)

    def forward(self, img, seg):
        feature_maps1, feature_maps2, feature_maps3, feature_maps4, feature_maps5, feature_maps6 = self.nnunet_feature_maps(img)
        classification = self.GEM_head(feature_maps1, feature_maps2, feature_maps3,feature_maps4,feature_maps5, seg)
        return classification, feature_maps1

class GEM_multiple_T1_T2_classification(nn.Module):
    def __init__(self, nnunet_pathway_t2, nnunet_pathway_t1, frozen_decoder, in_channels,label_num, modality_type):
        super(GEM_multiple_T1_T2_classification, self).__init__()
        self.nnunet_feature_maps1 = nnUnet_feature_maps_multiple(nnunet_pathway_t1, frozen_decoder)
        self.nnunet_feature_maps2 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.GEM_head = t1_t2_GEM_head(in_channels, label_num, modality_type)

    def forward(self, t1, t2, seg):
        t1_1, t1_2, t1_3, t1_4, t1_5, t1_6 = self.nnunet_feature_maps1(t1)
        t2_1,t2_2, t2_3, t2_4, t2_5, t2_6 = self.nnunet_feature_maps2(t2)
        classification = self.GEM_head(seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1,t2_2, t2_3, t2_4, t2_5)
        return classification, t1_1

class GeM_mult_T1_T2_seg_class(nn.Module):
    '''
    like GEM_multiple_T1_T2_classification, but here we fine tune the segmentation (and not like idiots)
    '''
    def __init__(self, nnunet_pathway_t2, nnunet_pathway_t1, frozen_decoder, in_channels,label_num, modality_type):
        super(GeM_mult_T1_T2_seg_class, self).__init__()
        self.nnunet_feature_maps1 = nnUnet_feature_maps_multiple(nnunet_pathway_t1, frozen_decoder)
        self.nnunet_feature_maps2 = nnUnet_feature_maps_multiple(nnunet_pathway_t2, frozen_decoder)
        self.GEM_head = t1_t2_GEM_head(in_channels, label_num, modality_type)
        self.seg_head = get_class2_segmentation_head(nnunet_pathway_t2)

        # for learned lvl seg head:
        self.classifier_head = t1_t2_GEM_classifier(in_channels, label_num, modality_type=modality_type)
        self.lvl_seg_head = Learn_lvl_seg_masks()

    def forward(self, t1, t2, seg, train_seg = False, post_train_seg = False):
        # extract feature maps:
        t1_1, t1_2, t1_3, t1_4, t1_5, t1_6 = self.nnunet_feature_maps1(t1)
        t2_1, t2_2, t2_3, t2_4, t2_5, t2_6 = self.nnunet_feature_maps2(t2)

        # get single segmentation, resolution = same as full image
        t2_features = [t2_1, t2_2, t2_3, t2_4, t2_5]
        # learned_seg = torch.sigmoid(self.seg_head(t2_1))
        # if train_seg:
        #     classification = self.GEM_head(learned_seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
        # else:
        #     for p in self.seg_head.parameters():
        #         p.requires_grad = False
        #     if post_train_seg:
        #         classification = self.GEM_head(learned_seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
        #     else:
        #         classification = self.GEM_head(seg, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)

        # get segmentation maps from different resolutions:
        seg_1, seg_2, seg_3, seg_4, seg_5 = self.lvl_seg_head(t2_features)

        if train_seg:
            classification = self.classifier_head(seg_1, seg_2, seg_3, seg_4, seg_5, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
        else:
            for p in self.seg_head.parameters():
                p.requires_grad = False
            if post_train_seg:
                classification = self.classifier_head(seg_1, seg_2, seg_3, seg_4, seg_5, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
            else:
                ds_seg_1, ds_seg_2, ds_seg_3, ds_seg_4, ds_deg_5 = down_sampling_seg(seg)
                classification = self.classifier_head(ds_seg_1, ds_seg_2, ds_seg_3, ds_seg_4, ds_deg_5, t1_1, t1_2, t1_3, t1_4, t1_5, t2_1, t2_2, t2_3, t2_4, t2_5)
        # ifssss...


        return classification, seg_1
