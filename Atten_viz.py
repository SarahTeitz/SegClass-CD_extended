import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import argparse
import pickle
import os
import torchio as tio
from models import GEM_multiple_T1_T2_classification, GEM_multiple_classification
from utilities import test_tranformations, make_subjects, pad_to_batch_max_collate


#
# test_ids= 'SRMM000002895849' # check format - with the S -is in validation in fold 1
# test_labels = np.array((0,0,0,0,0,0,0,0)) # [000000]

test_ids= 'SRMM000003551556' # check format - with the S - fold 1
test_labels = np.array((1,0,0,1,0,1,1,1)) # [000000]

with open("/argusdata4/sarah.teitz/data/classification/t1_splits_5folds.pkl", "rb") as f:
    splits = pickle.load(f)

# for fold_idx, fold in enumerate(splits["folds"]):
#     val_ids, val_labels = fold["val"]
#
#     if test_ids in val_ids:
#         idx = list(val_ids).index(test_ids)
#
#         print(f"Found in fold {fold_idx}")
#         print("Validation index:", idx)
#         print("Labels:", val_labels[idx])
#         break
# else:
#     print("ID not found in any validation set")

parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, default='modality_atten_t12_0.0001', help='experiment name_name')
parser.add_argument('--model', type=str, default='t1_t2_classification', help='model_name')
parser.add_argument('--frozen_decoder', type=bool, default=True, help= 'is the decoder frozen or not')
parser.add_argument('--labelnum', type=int, default=8, help='trained samples')
parser.add_argument('--dilation', type=int, default=3, help= 'segmentation dilation')
parser.add_argument('--batch_size', type=int, default=1, help='batch_size of data per gpu')
parser.add_argument('--spacing', type=float, default= [1,1,5.5], nargs="+", help= '[H, W, D]')
parser.add_argument('--gpu', type=str, default='3', help='GPU to use')
parser.add_argument('--feature_maps', type = int, default= 32, help='how many feature maps as the output of DINOv3')
# parser.add_argument('--simple_pooling', type=bool, default=False, help='if to use average (True) or attention pooling(False)')
parser.add_argument('--T1_only', type=bool, default=False, help='if training single contrast with T1')
parser.add_argument('--feature_map_levels', type=int, default= 6, help= 'how many levels of feature maps are we using')
parser.add_argument('--if_modality', type=bool, default= True, help= 'should we have no modality weighting at all')
args = parser.parse_args()

img_dir = '/argusdata3/EPIRN/processed_data/mor_t2_coronal_nifty/'
seg_dir = '/argusdata4/ang.a/EPI-IRN/AutoSegmentation/'
T1_dir = '/argusdata4/ang.a/EPI-IRN/T1'
pretrain_nnunet_path = "/argusdata4/naamagav/nnunet_finetune/original_results/Dataset001_MRI/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres" #trained in the lab
pretrain_t1_nnunet_path = "/argusdata4/sarah.teitz/nnUnet/nnUNet_results/Dataset013_EPIT1/nnUNetTrainer__nnUNetPlans__3d_fullres" # trained based on t2 segmentations, t1 images

snapshot_path = "/argusdata4/sarah.teitz/classification/{}_{}_labeled/{}".format(args.exp,
                                                                                   args.labelnum, args.model) #where to save the files
metric_path = "/argusdata4/sarah.teitz/classification/modality_atten_t12_0.0001_8_labeled/t1_t2_classification/summary_mean_std.csv"

os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
if args.gpu.lower() == 'cpu' or args.gpu == '-1':
    device = torch.device('cpu')
else:
    # set BEFORE any CUDA calls (e.g., is_available) so indexing remaps
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        # first visible GPU is index 0 from here on
        device = torch.device('cuda:0')
        torch.cuda.set_device(0)

model_name = args.model
in_channels = 320 if model_name=='nnUnet_encoder' else 800 if model_name=='GEM_multiple_classification' else 1600 if model_name=='t1_t2_classification'or model_name == 't2_t2_classification' else 32 #used to be 800 for 5 feature mapssimple_pooling = args.simple_pooling
if_T1_only = args.T1_only
num_classes = args.labelnum
if_modality = args.if_modality
frozen_decoder = args.frozen_decoder
dilation = args.dilation
spacing = args.spacing
label_map = {1:0, 3:0, 4:0, 5:0, 6:0, 7:2}
permute_orientation = (0,1,4,2,3)
if_add_t1 = False

thresholds = np.array([
    0.497,  # inflammation
    0.690,  # fistula
    0.702,  # mesenteric edema
    0.495,  # stenosis
    0.549,  # comb sign
    0.515,  # wall thickness
    0.528,  # enhancement
    0.510   # prestenotic dil
])

def normalize_map(x, eps=1e-8):
    x = x.detach().cpu()
    x = x - x.min()
    return x / (x.max() + eps)

def gradcam_3d(feature_map, target_logit):
    # feature_map: [1, C, D, H, W]
    grads = torch.autograd.grad(
        target_logit,
        feature_map,
        retain_graph=True,
        create_graph=False
    )[0]

    weights = grads.mean(dim=(2, 3, 4), keepdim=True)
    cam = (weights * feature_map).sum(dim=1, keepdim=True)
    cam = F.relu(cam)
    return normalize_map(cam[0, 0])  # [D, H, W]

def gem_level_attribution(fmap, mask, pool, target, out_shape):
    """
    fmap:   [1, C, d, h, w]
    mask:   [1, 1, d, h, w]
    pool:   corresponding MaskedGeMPool
    target: logits[0, label_idx]
    out_shape: original [D,H,W]
    """

    grad = torch.autograd.grad(
        target,
        fmap,
        retain_graph=True,
        create_graph=False
    )[0]  # [1,C,d,h,w]

    p = torch.clamp(pool.p, 1e-3, 10.0)

    # GeM contribution inside the trained/seen mask
    gem_contrib = F.relu(fmap).clamp_min(1e-6).pow(p)

    # label-specific sensitivity
    label_contrib = F.relu(gem_contrib * grad)

    # collapse channels into one spatial map
    heat = label_contrib.sum(dim=1, keepdim=True)

    # keep only masked area
    heat = heat * mask.clamp(0, 1)

    # upsample back to original image resolution
    heat_up = F.interpolate(
        heat,
        size=out_shape,
        mode="trilinear",
        align_corners=False,
    )

    return normalize_map(heat_up[0, 0])

def explain_multilevel_t1_t2(model, t1, t2, seg, label_idx):
    model.eval()

    t1_maps = model.nnunet_feature_maps1(t1)
    t2_maps = model.nnunet_feature_maps2(t2)

    t1_maps = t1_maps[:5]
    t2_maps = t2_maps[:5]

    for fmap in t1_maps + t2_maps:
        fmap.requires_grad_(True)
        fmap.retain_grad()

    mask1 = seg.float()
    mask2 = F.max_pool3d(seg.float(), kernel_size=(1,2,2), stride=(1,2,2))
    mask3 = F.max_pool3d(seg.float(), kernel_size=(1,4,4), stride=(1,4,4))
    mask4 = F.max_pool3d(seg.float(), kernel_size=(2,8,8), stride=(2,8,8))
    mask5 = F.max_pool3d(seg.float(), kernel_size=(4,16,16), stride=(4,16,16))
    masks = [mask1, mask2, mask3, mask4, mask5]

    logits = model.GEM_head(
        seg,
        t1_maps[0], t1_maps[1], t1_maps[2], t1_maps[3], t1_maps[4],
        t2_maps[0], t2_maps[1], t2_maps[2], t2_maps[3], t2_maps[4],
    )

    target = logits[0, label_idx]
    out_shape = seg.shape[2:]  # [D,H,W]

    pools_t1 = [
        model.GEM_head.GEM_head.t1pool1,
        model.GEM_head.GEM_head.t1pool2,
        model.GEM_head.GEM_head.t1pool3,
        model.GEM_head.GEM_head.t1pool4,
        model.GEM_head.GEM_head.t1pool5,
    ]

    pools_t2 = [
        model.GEM_head.GEM_head.t2pool1,
        model.GEM_head.GEM_head.t2pool2,
        model.GEM_head.GEM_head.t2pool3,
        model.GEM_head.GEM_head.t2pool4,
        model.GEM_head.GEM_head.t2pool5,
    ]

    t1_level_maps = [
        gem_level_attribution(fmap, mask, pool, target, out_shape)
        for fmap, mask, pool in zip(t1_maps, masks, pools_t1)
    ]

    t2_level_maps = [
        gem_level_attribution(fmap, mask, pool, target, out_shape)
        for fmap, mask, pool in zip(t2_maps, masks, pools_t2)
    ]

    t1_total = normalize_map(torch.stack(t1_level_maps).mean(dim=0))
    t2_total = normalize_map(torch.stack(t2_level_maps).mean(dim=0))
    total = normalize_map(t1_total + t2_total)

    return {
        "logit": target.detach(),
        "probability": torch.sigmoid(target.detach()),
        "t1_levels": t1_level_maps,
        "t2_levels": t2_level_maps,
        "t1_total": t1_total,
        "t2_total": t2_total,
        "total": total,
    }

def crop_constant_padding_2d(img2d, cam2d=None, seg2d=None, margin=5, eps=1e-6):
    """
    img2d: [H,W] numpy array
    cam2d/seg2d: same shape, optional
    """

    # gradient magnitude
    gy, gx = np.gradient(img2d.astype(np.float32))
    grad_mag = np.abs(gx) + np.abs(gy)

    # rows/cols with real image content
    content = grad_mag > eps

    rows = np.where(content.any(axis=1))[0]
    cols = np.where(content.any(axis=0))[0]

    if len(rows) == 0 or len(cols) == 0:
        return img2d, cam2d, seg2d

    r0 = max(0, rows[0] - margin)
    r1 = min(img2d.shape[0], rows[-1] + margin + 1)
    c0 = max(0, cols[0] - margin)
    c1 = min(img2d.shape[1], cols[-1] + margin + 1)

    img_crop = img2d[r0:r1, c0:c1]
    cam_crop = cam2d[r0:r1, c0:c1] if cam2d is not None else None
    seg_crop = seg2d[r0:r1, c0:c1] if seg2d is not None else None

    return img_crop, cam_crop, seg_crop
def save_middle_slice(img, cam, seg, out_png, title):
    d = cam.shape[0] // 2 -5
    transposed_image = img[0, 0, d].detach().cpu().numpy().T
    transposed_seg = seg[d].T
    transposed_seg = np.ma.masked_where(transposed_seg == 0, transposed_seg)
    transposed_cam = cam[d].T
    # ------
    img_crop, cam_crop, seg_crop = crop_constant_padding_2d(
        transposed_image,
        transposed_cam,
        transposed_seg,
        margin=0,
        eps=1e-5,
    )

    # -------

    # ys, xs = np.where(mask)
    #
    # margin = 20
    #
    # y0 = max(0, ys.min() - margin)
    # y1 = min(mask.shape[0], ys.max() + margin)
    #
    # x0 = max(0, xs.min() - margin)
    # x1 = min(mask.shape[1], xs.max() + margin)
    #
    # img_crop = transposed_image[y0:y1, x0:x1]
    # cam_crop = transposed_cam[y0:y1, x0:x1]
    # seg_crop = transposed_seg[y0:y1, x0:x1]
    plt.figure(figsize=(6, 6))
    plt.imshow(img_crop, cmap="gray")
    plt.imshow(seg_crop,cmap="Blues",alpha=0.45,vmin=0,vmax=1)
    plt.imshow(cam_crop, alpha=0.50, cmap="hot")
    # plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(
        out_png,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0
    )
    plt.close()


for fold_num in range(5):
    if fold_num== 1:

        fold_path = os.path.join(snapshot_path, f'fold_{fold_num}')

        # load best model:
        best_model_path = os.path.join(fold_path, '{}_best_model.pth'.format(args.model))

        # model:
        if model_name == 'GEM_multiple_classification':
            if if_T1_only:
                model = GEM_multiple_classification(pretrain_t1_nnunet_path, frozen_decoder, in_channels,
                                                    num_classes).to(device)
            else:
                model = GEM_multiple_classification(pretrain_nnunet_path, frozen_decoder, in_channels, num_classes).to(
                    device)
            collate_multiples = (128, 128, 16)
        elif model_name == 't1_t2_classification':
            model = GEM_multiple_T1_T2_classification(pretrain_nnunet_path,pretrain_t1_nnunet_path, frozen_decoder, in_channels, num_classes, if_modality).to(device)
            collate_multiples = (128, 128, 16)
            if_add_t1 = True

        model.load_state_dict(torch.load(best_model_path), strict=False)
        model.eval()

        transform = test_tranformations(
            spacing=spacing, label_map=label_map, dilation=dilation, if_add_t1=if_add_t1)

        test_subjects = make_subjects(test_ids, test_labels, seg_dir, T1_dir, if_add_t1, if_T1_only)
        test_data = tio.SubjectsDataset(test_subjects, transform=transform)
        test_loader = tio.SubjectsLoader(test_data, batch_size=1, pin_memory=True, shuffle=False,
                                         collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2',
                                                                                       multiples=collate_multiples))

        for batch_num in test_loader:  # maybe add in batch? need to fix because of torchIO?
            # batch is a dict of torchio.Tensors
            img_batch = batch_num['t2'].permute(*permute_orientation)  # shape [B, 1, D, H, W]
            seg_batch = batch_num['t2_seg'].permute(*permute_orientation)  # shape [B, 1, D, H, W]
            y_batch = batch_num['class_label']  # shape [B, num_classes]
            # print(img_batch.dtype)

            img, segment, y = img_batch.to(device), seg_batch.to(device), y_batch.to(device)
            if if_add_t1:
                t1_img_batch = batch_num['t1'].permute(
                    *permute_orientation)  # shape [B, 1, D, H, W] for nnUnet, [B, 1, W, D, H] for MAE
                t1 = t1_img_batch.to(device)

                y_pred_logits, _ = model(t1, img, segment)
                y_pred = torch.sigmoid(y_pred_logits)
                pred_binary = (y_pred.detach().cpu().numpy() >= thresholds).astype(int)

                # t1, t2, segment are [1, 1, D, H, W]
                # t1.requires_grad_(True)
                # img.requires_grad_(True)
                #
                # # manually run the feature extractors so we can keep tensors
                # t1_maps = model.nnunet_feature_maps1(t1)
                # t2_maps = model.nnunet_feature_maps2(img)
                #
                # for fmap in t1_maps[:5] + t2_maps[:5]:
                #     fmap.retain_grad()
                #
                # logits = model.GEM_head(
                #     segment,
                #     t1_maps[0], t1_maps[1], t1_maps[2], t1_maps[3], t1_maps[4],
                #     t2_maps[0], t2_maps[1], t2_maps[2], t2_maps[3], t2_maps[4],
                # )
                #
                label_idx = 3  # change to the requested label
                print(pred_binary[0])
                if pred_binary[0,label_idx] == test_labels[label_idx]:
                    print(pred_binary[0,label_idx],test_labels[label_idx])
                    print("all good")
                else:
                    print("issues with predictions")
                # target = logits[0, label_idx]
                #
                # t1_cam = gradcam_3d(t1_maps[0], target)
                # t2_cam = gradcam_3d(t2_maps[0], target)
                results = explain_multilevel_t1_t2(model, t1, img, segment, label_idx)

                t2_np = img[0, 0].detach().cpu().numpy()
                heat = results["total"].detach().cpu().numpy()
                t1_heat = results["t1_total"].detach().cpu().numpy()
                t2_heat = results["t2_total"].detach().cpu().numpy()
                t1_final_map = results["t1_levels"][1].detach().cpu().numpy()
                t2_final_map = results["t2_levels"][1].detach().cpu().numpy()

                # middle segment:
                seg = segment[0, 0].detach().cpu().numpy() # [D, H, W]

                # middle_d = seg[seg.shape[0] // 2 -5].T
                #
                # plt.figure(figsize=(6, 6))
                # plt.imshow(middle_d, cmap="gray")
                # plt.title(f"Ileum Middle Segment Slice")
                # plt.axis("off")
                # plt.savefig(f"/argusdata4/sarah.teitz/figures/maps/Segment{test_ids}.png", dpi=200)
                # plt.close()


                save_middle_slice(t1, t1_heat, seg, f"/argusdata4/sarah.teitz/figures/maps/T1_{test_ids}_fold{fold_num}heatmap.png", "T1 Feature Attribution Map")
                save_middle_slice(img, t2_heat, seg, f"/argusdata4/sarah.teitz/figures/maps/T2_{test_ids}_fold{fold_num}heatmap.png", "T2 Feature Attribution Map")
                 # need to save the middle slice that matches

                print("probability:", results["probability"].item())