# we want to show feature maps and other images that are interesting.

# imports:
import numpy as np
from pathlib import Path
import os
from models import FPN_classification,GeM_classification, MAE_encoder_classification, GEM_multiple_classification
import argparse
import pickle
import torch
import torchio as tio
from utilities import make_subjects, test_tranformations, pad_to_batch_max_collate, MAE_tranformations
from sklearn.metrics import precision_recall_fscore_support, multilabel_confusion_matrix, cohen_kappa_score, average_precision_score
import pandas as pd
from matplotlib import pyplot as plt
from torchvision.utils import save_image
import torch.nn.functional as F
from PIL import Image


# pass a single patient and get the feature maps.

'''
what do I need: 
list of patients that the prediction was correct
run an image from the list through the model
get the feature map
'''




parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, default='head_nnUnet_5fm_0.0001', help='experiment name_name')
parser.add_argument('--model', type=str, default='GEM_multiple_classification', help='model_name')
parser.add_argument('--frozen_decoder', type=bool, default=False, help= 'is the decoder frozen or not')
parser.add_argument('--labelnum', type=int, default=6, help='trained samples')
parser.add_argument('--dilation', type=int, default=3, help= 'segmentation dilation')
parser.add_argument('--batch_size', type=int, default=1, help='batch_size of data per gpu')
parser.add_argument('--spacing', type=list, default= [1,1,5.5], help= '[H, W, D]')
parser.add_argument('--feature_maps', type = int, default= 32, help='how many feature maps as the output of DINOv3')
parser.add_argument('--simple_pooling', type=bool, default=False, help='if to use average (True) or attention pooling(False)')
args = parser.parse_args()

# path:
img_dir = '/argusdata3/EPIRN/processed_data/mor_t2_coronal_nifty/'
seg_dir = '/argusdata4/ang.a/EPI-IRN/AutoSegmentation/'
T1_dir = '/argusdata4/ang.a/EPI-IRN/T1'
pretrain_nnunet_path = "/argusdata4/naamagav/nnunet_finetune/original_results/Dataset001_MRI/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres" #trained in the lab
Dino_path = '/tcmldrive/users/sarah.teitz/dinov3-vits16-pretrain-lvd1689m/' # small Dinov3 model

# load data split and paths
if args.labelnum== 6:
    with open("/synology-data/users/sarah.teitz/data/classification/t2_ileum_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)
elif args.labelnum == 1:
    with open("/synology-data/users/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)

# snapshots:
# snapshot:
snapshot_path = "/synology-data/users/sarah.teitz/classification/{}_{}_labeled/{}".format(args.exp,
                                                                                   args.labelnum, args.model) #where to save the files

# parameters:
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch_size = args.batch_size
num_classes = args.labelnum
model_name = args.model
frozen_decoder = args.frozen_decoder
dilation = args.dilation
spacing = [1,1,5] if 'MAE' in model_name else args.spacing  # H, W, D
label_map = {1:0, 3:0, 4:0, 5:0, 6:0, 7:2}
pool_D, pool_H, pool_W = 32, 128,128
transform = MAE_tranformations(spacing=spacing, label_map=label_map, dilation=dilation) if 'MAE' in model_name else test_tranformations(spacing=spacing, label_map=label_map, dilation=dilation)
feature_mps_num = args.feature_maps
k_sample_points = torch.tensor([2048]).to(device)
learn_disp = True
permute_orientation =  (0,1,3,4,2) if 'MAE' in model_name else (0,1,4,2,3)
in_channels = 1 if 'MAE' in model_name else 320 if model_name=='nnUnet_encoder' else 800 if model_name=='GEM_multiple_classification' else 32
simple_pooling = args.simple_pooling

class GradCAM3D:
    """
    3D Grad-CAM for multilabel or multiclass classifiers.
    Produces a CAM volume per sample (and optionally per label).
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None  # [B, C, D, H, W]
        self.gradients = None    # [B, C, D, H, W]

        self._h_fwd = target_layer.register_forward_hook(self._forward_hook)
        # self._h_bwd = target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        # out: [B, C, D, H, W]
        if not torch.is_tensor(out):
            raise RuntimeError(f"Target layer output is not a Tensor, got: {type(out)}")

        self.activations = out

        def _save_grad(grad):
            self.gradients = grad

        out.register_hook(_save_grad)

    def close(self):
        self._h_fwd.remove()

    # def _backward_hook(self, module, grad_input, grad_output):
    #     # grad_output[0]: [B, C, D, H, W]
    #     self.gradients = grad_output[0]

    # @torch.no_grad()
    def _normalize(self, cam: torch.Tensor, eps: float = 1e-8):
        # cam: [B, 1, D, H, W] normalize per-sample
        b = cam.shape[0]
        cam_ = cam.view(b, -1)
        cam_min = cam_.min(dim=1, keepdim=True).values.view(b, 1, 1, 1, 1)
        cam_max = cam_.max(dim=1, keepdim=True).values.view(b, 1, 1, 1, 1)
        return (cam - cam_min) / (cam_max - cam_min + eps)

    def __call__(
        self,
        img: torch.Tensor,
        seg: torch.Tensor,
        target_label: int,
        *,
        use_logits: bool = True,
        output_is_logits: bool = True,
        upsample_to_input: bool = True,
    ) -> torch.Tensor:
        """
        x: [B, Cin, D, H, W]
        target_label: index of the label to explain (for multilabel, one label at a time)
        Returns cam: [B, 1, D, H, W] (upsampled to input size by default)
        """
        self.model.eval()

        # Forward
        out, _ = self.model(img, seg)

        # Expect out: [B, L] for multilabel (pre-sigmoid logits preferred)
        if out.ndim != 2:
            raise ValueError(f"Expected model output shape [B, L], got {tuple(out.shape)}")

        if not output_is_logits and use_logits:
            # If your model outputs probabilities already, convert to "pseudo-logits" cautiously.
            # Better: modify model to return logits.
            out = torch.log(out.clamp_min(1e-8) / (1 - out).clamp_min(1e-8))

        score = out[:, target_label].sum()
        print("score.requires_grad =", score.requires_grad)
        print("out.requires_grad   =", out.requires_grad)

        # Backward
        self.model.zero_grad(set_to_none=True)
        score.backward(retain_graph=True)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Hooks did not capture activations/gradients. Check target_layer.")

        # Compute weights: global average pool gradients over (D,H,W)
        # gradients: [B, C, D, H, W] -> weights [B, C, 1, 1, 1]
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)

        # Weighted sum of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [B,1,D',H',W']
        cam = F.relu(cam)

        # Upsample CAM to input resolution
        if upsample_to_input and cam.shape[-3:] != img.shape[-3:]:
            cam = F.interpolate(cam, size=img.shape[-3:], mode="trilinear", align_corners=False)

        cam = self._normalize(cam)
        return cam

    def close(self):
        self._h_fwd.remove()
        # self._h_bwd.remove()


if __name__ == "__main__":
    for fold_num, fold in enumerate(splits["folds"]):

        fold_path = os.path.join(snapshot_path, f'fold_{fold_num}')

        # load best model:
        best_model_path = os.path.join(fold_path, '{}_best_model.pth'.format(args.model))

        # model:
        if model_name == 'MAE_encoder':
            model = MAE_encoder_classification(device, num_classes, simple_pooling).to(device)
            collate_multiples = (1, 1, 1)
        elif model_name == 'GEM_multiple_classification':
            model = GEM_multiple_classification(pretrain_nnunet_path, frozen_decoder, in_channels, num_classes).to(device)
            collate_multiples = (128, 128, 16)



        model.load_state_dict(torch.load(best_model_path), strict=False)
        model.eval()

        #bring the data + transformations:
        test_ids, test_labels = fold['val']
        test_subjects = make_subjects(test_ids, test_labels, seg_dir, T1_dir)
        test_data = tio.SubjectsDataset(test_subjects, transform=transform)
        test_loader = tio.SubjectsLoader(test_data, batch_size=batch_size, num_workers=4, pin_memory=True, shuffle=False,
                                        collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2',
                                                                                      multiples=collate_multiples))

        # cuda everything and run:
        y_pred_list = []
        y_list = []
        succesful_preds_ids = []
        succesful_y = []
        for batch_num in test_loader:  # maybe add in batch? need to fix because of torchIO?
            # batch is a dict of torchio.Tensors
            img_batch = batch_num['t2'].permute(*permute_orientation)  # shape [B, 1, D, H, W]
            seg_batch = batch_num['t2_seg'].permute(*permute_orientation)  # shape [B, 1, D, H, W]
            y_batch = batch_num['class_label']  # shape [B, num_classes]
            ids = batch_num['ids']
            print(ids)
            # print(img_batch.dtype)

            img, segment, y = img_batch.to(device), seg_batch.to(device), y_batch.to(device)
            y_pred, _ = model(img, segment)
            y_pred_numpy, y_numpy = y_pred.detach().cpu().numpy(), y.detach().cpu().numpy()
            y_pred_list.append(y_pred_numpy)
            y_list.append(y_numpy)

            y_pred_bin = (y_pred_numpy >= 0.5).astype(int) if y_pred_numpy.dtype.kind in "fc" else (y_pred_numpy > 0).astype(int)
            y_true_bin = (y_numpy > 0).astype(int)

            if np.array_equal(y_pred_bin, y_true_bin):
                succesful_preds_ids.append(ids)
                succesful_y.append(y_true_bin)

        # y_true = np.concatenate(y_list, axis=0)
        # y_score = np.concatenate(y_pred_list, axis=0)
        print(succesful_preds_ids)
        # once I have a list of successful ids, I can load them individually and get the feature maps.
        image_subject = make_subjects(succesful_preds_ids[0], succesful_y[0], seg_dir, T1_dir)
        image_data = tio.SubjectsDataset(image_subject, transform=transform)
        image_loader = tio.SubjectsLoader(image_data, batch_size=batch_size, num_workers=4, pin_memory=True, shuffle=False,
                                         collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2',
                                                                                       multiples=collate_multiples))
        for batch_num in image_loader:
            img_batch = batch_num['t2'].permute(0, 1, 4, 2, 3)  # shape [B, 1, D, H, W]
            seg_batch = batch_num['t2_seg'].permute(0, 1, 4, 2, 3)  # shape [B, 1, D, H, W]
            y_batch = batch_num['class_label']  # shape [B, num_classes]
            img, segment, y = img_batch.to(device), seg_batch.to(device), y_batch.to(device)
            # y_pred, feature_maps = model(img, segment)

            save_dir = Path(snapshot_path) /f'{fold_num}'/ "images"  # new folder path
            save_dir.mkdir(parents=True, exist_ok=True)

            target_layer = model.nnunet_feature_maps.encoder_decoder.decoder.stages[-1]

            cam3d = GradCAM3D(model, target_layer=target_layer)
            label_idx = 5  # explain label 7
            cam = cam3d(img, segment, target_label=label_idx, output_is_logits=True)  # [B,1,D,H,W] in [0,1]

            cam_cpu = cam.detach().cpu()  # [B,1,D,H,W]

            for b in range(cam_cpu.shape[0]):
                cam_vol = cam_cpu[b, 0]  # [D,H,W]

                sample_dir = save_dir / f"label_{label_idx}_sample_{b}"
                sample_dir.mkdir(parents=True, exist_ok=True)

                for z in range(cam_vol.shape[0]):
                    slice_ = cam_vol[z]  # [H,W] or [W,H]
                    slice_ = (slice_ * 255).clamp(0, 255).byte().numpy()

                    Image.fromarray(slice_).save(
                        sample_dir / f"z_{z:03d}.png"
                    )

            cam3d.close()


            # B, C, Z, H, W = feature_maps.shape  # 1, 32, 32, 128, 128

            # for c in range(C):  # loop over volumes
            #     for z in range(Z):  # loop over slices
            #         slice_ = feature_maps[:, c, z]  # [128, 128]
            #
            #         # normalize to [0, 1] for saving
            #         s_min = slice_.min()
            #         s_max = slice_.max()
            #         slice_norm = (slice_ - s_min) / (s_max - s_min + 1e-8)
            #
            #         # add channel dimension -> [1, H, W]
            #         slice_norm = slice_norm.unsqueeze(0)
            #
            #         filename = os.path.join(save_dir, f"vol{c:02d}_slice{z:02d}.png")
            #         save_image(slice_norm, filename)
            #
            # print("Saved all slices to", save_dir)




