# there are 15 classes with more than 3% frequency, there are 9 ileum classes total.

# imports:
import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, ExponentialLR
import argparse
import logging
import torch
from torch import nn
import pickle
from utilities import plot_and_save_losses, img_tranformations, make_subjects, pad_to_batch_max_collate, seed_all, seed_worker, grad_report, test_tranformations, MAE_tranformations, make_optimizer, label_weights
from models import FPN_classification, GeM_classification,nnUnet_encoder_classification, GEM_multiple_classification, GEM_multiple_T1_T2_classification, GEM_levels_classification, GEM_multiple_T2_T2_classification
from validation import validation
import torchio as tio
import numpy as np
from torch.utils.data import WeightedRandomSampler

# args:
print("ARGS:", sys.argv) # sanity check for arguments!

parser = argparse.ArgumentParser()
parser.add_argument('--exp', type=str, default='', help='experiment name_name')
parser.add_argument('--model', type=str, default='t1_t2_classification', help='model_name') # FPN_classification or DINO_classification  or GeM_classification
parser.add_argument('--frozen_decoder', type=bool, default=False, help= 'is the decoder frozen or not')
parser.add_argument('--max_epochs', type=int, default=20, help='maximum epochs to train') #try 200
parser.add_argument('--batch_size', type=int, default=1, help='batch_size of data per gpu')
parser.add_argument('--base_lr', type=float, default=0.0001, help='Learning rate for training') #
parser.add_argument('--labelnum', type=int, default=8, help='trained samples')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--accum_steps', type=int, default=8, help='how many micro-batches to accumulate for gradient accum')
parser.add_argument('--gpu', type=str, default='3', help='GPU to use')
parser.add_argument('--dilation', type=int, default=3, help= 'segmentation dilation')
parser.add_argument('--spacing', type=float, default= [1,1,5.5], nargs="+", help= '[H, W, D]')
parser.add_argument('--feature_maps', type = int, default= 32, help='how many feature maps as the output of DINOv3')
# parser.add_argument('--simple_pooling', type=bool, default=False, help='if to use average (True) or attention pooling(False)')
parser.add_argument('--T1_only', type=bool, default=False, help='if training single contrast with T1')
parser.add_argument('--feature_map_levels', type=int, default= 6, help= 'how many levels of feature maps are we using')
parser.add_argument('--if_modality', type=bool, default= True, help= 'should we have no modality weighting at all')

args = parser.parse_args()

# add a part about seeds - to keep the results the same from training to training:
seed = args.seed
seed_all(seed)
g = torch.Generator().manual_seed(seed)

# snapshot:
snapshot_path = "/argusdata4/sarah.teitz/classification/{}_{}_labeled/{}".format(args.exp,
                                                                                   args.labelnum, args.model) #where to save the files
# path:
img_dir = '/argusdata3/EPIRN/processed_data/mor_t2_coronal_nifty/'
seg_dir = '/argusdata4/ang.a/EPI-IRN/AutoSegmentation'
T1_dir = '/argusdata4/ang.a/EPI-IRN/T1'
pretrain_nnunet_path = "/argusdata4/naamagav/nnunet_finetune/original_results/Dataset001_MRI/nnUNetTrainer__nnUNetResEncUNetMPlans__3d_fullres" #trained in the lab
pretrain_t1_nnunet_path = "/argusdata4/sarah.teitz/nnUnet/nnUNet_results/Dataset013_EPIT1/nnUNetTrainer__nnUNetPlans__3d_fullres" # trained based on t2 segmentations, t1 images
Dino_path = '/tcmldrive/users/sarah.teitz/dinov3-vits16-pretrain-lvd1689m/' # small Dinov3 model

# load data split and paths:
if args.labelnum== 6:
    with open("/argusdata4/sarah.teitz/data/classification/t2_ileum_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)
elif args.labelnum == 1:
    with open("/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)
elif args.labelnum == 8:
    with open("/argusdata4/sarah.teitz/data/classification/t1_t2_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)
elif args.labelnum == 7:
    with open("/argusdata4/sarah.teitz/data/classification/t1_splits_5folds.pkl", 'rb') as f: # '/argusdata4/sarah.teitz/data/classification/ileum_thick_splits_5folds.pkl' for one class
        splits = pickle.load(f)
# for overfitting on a small dataset:
# with open('/argusdata4/sarah.teitz/data/classification/ileum_subset_singlefold.pkl', 'rb') as f:
#     splits = pickle.load(f)

# parameters:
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
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# type of model:
model_name = args.model
frozen_decoder = args.frozen_decoder
# put here a line of if FPN_classification, then the parameters are: and if DINOv3, the parameters are...
max_epochs = args.max_epochs
base_lr = args.base_lr
batch_size = args.batch_size
num_classes = args.labelnum
accum_steps =args.accum_steps
dilation = args.dilation
spacing = [1,1,5] if 'MAE' in model_name else args.spacing  # H, W, D
label_map = {1:0, 3:0, 4:0, 5:0, 6:0, 7:2}
pool_D, pool_H, pool_W = 32,128,128
weighted_class = torch.tensor(1).to(device)# 6:torch.tensor([6.37,32.38,41.48,9.26,4.98,12.63]).to(device)# ileum only - all nine: [6.37,32.38,41.48,9.26,6.44,16.98,4.98,5.39,12.63]
pos_weight = torch.tensor(1.364).to(device) if num_classes==1 else torch.tensor([2.025,14.379,18.698,3.396,1.364,4.996]).to(device) if num_classes==6 else torch.tensor([2.04,14.52,19.01,3.40,7.06,1.37,1.54,4.99]).to(device) if num_classes==8 else torch.tensor([2.04,14.52,3.40,7.06,1.37,1.54,4.99]).to(device)
use_amp = False # AMP was what caused the exploding gradients in the overfitting run
feature_mps_num = args.feature_maps
# k_sample_points = torch.tensor([0, 7584, 4755, 1265, 2975, 624, 808, 1]).to(device)
k_sample_points = torch.tensor([2048]).to(device)
learn_disp = True
eps = 0.1
permute_orientation =  (0,1,3,4,2) if 'MAE' in model_name else (0,1,4,2,3)
in_channels = 1 if 'MAE' in model_name else 320 if model_name=='nnUnet_encoder' else 800 if model_name=='GEM_multiple_classification' else 1600 if model_name=='t1_t2_classification'or model_name == 't2_t2_classification' else 32 #used to be 800 for 5 feature maps
num_workers = 2 if 'MAE' in model_name else 4
# simple_pooling = args.simple_pooling
if_add_t1 = False
if_T1_only = args.T1_only
levels_num = args.feature_map_levels
if_modality = args.if_modality

if __name__ == "__main__":
    # make logger file
    if not os.path.exists(snapshot_path):
        os.makedirs(snapshot_path)

    logging.basicConfig(filename=snapshot_path + "/log.txt",
                        level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s',
                        datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(sys.argv[0])
    writer = SummaryWriter(snapshot_path + '/log')


    # fold scores:
    fold_scores = []

    # folds:
    for fold_num, fold in enumerate(splits["folds"]):
        # if fold_num == 1: # for testing purposes
        #     break
        fold_path = os.path.join(snapshot_path, f'fold_{fold_num}')
        #make a folder for the fold:
        if not os.path.exists(fold_path):
            os.makedirs(fold_path)

        # model:
        if model_name == 'FPN_classification':
            model = FPN_classification(pretrain_nnunet_path, pool_D, pool_H, pool_W, frozen_decoder, k_sample_points, device, learn_disp = learn_disp).to(device)
            collate_multiples = (128,128,16)
        elif model_name == 'GeM_classification':
            model = GeM_classification(pretrain_nnunet_path, pool_D, pool_H, pool_W, frozen_decoder, in_channels, num_classes).to(device)
            collate_multiples = (128, 128, 16)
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
        elif model_name == 'nnUnet_encoder':
            model = nnUnet_encoder_classification(pretrain_nnunet_path, in_channels, num_classes).to(device)
            collate_multiples = (128, 128, 16)
        # elif model_name == 'GWAP_classification':
        #     model = nnUnet_GWAP_classification(pretrain_nnunet_path, frozen_decoder, in_channels, num_classes ).to(device)
        #     collate_multiples = (128, 128, 16)
        elif model_name == 'GEM_multiple_classification':
            if if_T1_only:
                model = GEM_multiple_classification(pretrain_t1_nnunet_path, frozen_decoder, in_channels, num_classes).to(device)
            else:
                model = GEM_multiple_classification(pretrain_nnunet_path, frozen_decoder, in_channels, num_classes).to(device)
            collate_multiples = (128, 128, 16)
        elif model_name == 'levels_classification':
            model = GEM_levels_classification(pretrain_nnunet_path, frozen_decoder, levels_num, num_classes).to(device)
            collate_multiples = (128, 128, 16)
        elif model_name == 't1_t2_classification':
            model = GEM_multiple_T1_T2_classification(pretrain_nnunet_path, pretrain_t1_nnunet_path, frozen_decoder, in_channels, num_classes, if_modality=if_modality).to(device)
            collate_multiples = (128, 128, 16)
            if_add_t1 = True
        elif model_name == 't2_t2_classification':
            model = GEM_multiple_T2_T2_classification(pretrain_nnunet_path, frozen_decoder,
                                                      in_channels, num_classes).to(device)
            collate_multiples = (128, 128, 16)
            if_add_t1 = True

        # transforms:
        train_transform = MAE_tranformations(spacing=spacing, label_map=label_map,
                                             dilation=dilation) if 'MAE' in model_name else img_tranformations(
            spacing=spacing, label_map=label_map, dilation=dilation, if_add_t1=if_add_t1)
        valid_transform = MAE_tranformations(spacing=spacing, label_map=label_map,
                                             dilation=dilation) if 'MAE' in model_name else test_tranformations(
            spacing=spacing, label_map=label_map, dilation=dilation, if_add_t1=if_add_t1)

        #check model:
        # for name, param in model.named_parameters():
        #     print(name, param.requires_grad)

        # Data
        train_ids, train_labels = fold['train']
        val_ids, val_labels = fold['val']

        # Dataset:
        train_subjects = make_subjects(train_ids,train_labels, seg_dir, T1_dir, if_add_t1, if_T1_only)
        val_subjects = make_subjects(val_ids, val_labels, seg_dir, T1_dir, if_add_t1, if_T1_only)

        train_data = tio.SubjectsDataset(train_subjects, transform=train_transform)
        val_data = tio.SubjectsDataset(val_subjects, transform=valid_transform)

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

        # Dataloader:
        train_loader = tio.SubjectsLoader(train_data, batch_size=batch_size, num_workers=num_workers, pin_memory=True,shuffle=True,collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2', multiples=collate_multiples), generator=g, worker_init_fn=seed_worker)
        val_loader = tio.SubjectsLoader(val_data, batch_size=batch_size, num_workers=num_workers, pin_memory=True,shuffle=False, collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2', multiples=collate_multiples), generator=g, worker_init_fn=seed_worker)

        # optimizer+schedular+loss:
        optimizer = make_optimizer(model_name, base_lr, model)
        # scheduler = ReduceLROnPlateau(optimizer, factor=0.5, mode='max', patience=2)  # huge epochs - patience of 1, overfit-5
        scheduler = ExponentialLR(optimizer, gamma=0.99)
        class_loss = nn.BCEWithLogitsLoss(weight=weighted_class, pos_weight=pos_weight)

        iterator = tqdm(range(args.max_epochs), ncols=70)
        epoch_num = 0
        best_score = 0
        train_loss = []
        val_loss = []
        print('start training')
        for epoch_num in iterator:
            running_loss = 0
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp) # to avoid small gradients
            optimizer.zero_grad(set_to_none=True)

            for batch_num, batch in enumerate(train_loader):
                # print(batch_num)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.float16):  # remove this block if not using AMP
                    # batch is a dict of torchio.Tensors
                    img_batch = batch['t2'].permute(*permute_orientation)  # shape [B, 1, D, H, W] for nnUnet, [B, 1, W, D, H] for MAE
                    seg_batch = batch['t2_seg'].permute(*permute_orientation)  # shape [B, 1, D, H, W] for nnUnet, [B, 1, W, D, H] for MAE
                    if if_add_t1:
                        t1_img_batch = batch ['t1'].permute(*permute_orientation) # shape [B, 1, D, H, W] for nnUnet, [B, 1, W, D, H] for MAE
                        t1 = t1_img_batch.to(device)
                    y_batch = batch['class_label']  # shape [B, num_classes]
                    # print(torch.unique(seg_batch))

                    # safety - in case my label gets lost during the augmentations:
                    seg_int = seg_batch.to(torch.long)
                    has_label2 = (seg_int == 2).any().item()  # True if any voxel == 2
                    if not has_label2:
                        print('missing ileum')
                        continue
                    # if seg_batch.shape != (1,1,368, 30, 448):
                    #     print(seg_batch.shape)

                    img, segment, y = img_batch.to(device),seg_batch.to(device), y_batch.to(device)
                    y_smooth = y * (1 - eps) + (1 - y) * eps
                    model.train()
                    if if_add_t1:
                        y_pred, _ = model(t1, img, segment)
                    else:
                        y_pred, _ = model(img, segment)
                    loss = class_loss(y_pred, y_smooth)/accum_steps
                    # print(loss.item())

                    running_loss += loss.item()

                if use_amp:
                    scaler.scale(loss).backward() # part of gradient accumulation
                    if batch_num % accum_steps == 0:
                        # optional: clip after unscaling so it’s on true grads
                        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)
                        print(float(total_norm))
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)  # or: optimizer.step()
                        scaler.update()  # (AMP only)
                        optimizer.zero_grad(set_to_none=True)
                else:
                    loss.backward()
                    if (batch_num+1) % accum_steps == 0:
                        # if batch_num % (accum_steps*350) == 0:
                        #     stats = grad_report(model)
                        # optional: clip after unscaling so it’s on true grads
                        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1e9)
                        print(float(total_norm))
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                # #check grads:
                # for name, param in model.named_parameters():
                #     if param.grad is None:
                #         print(f"{name}: NO grad (None)")
                #     else:
                #         print(f"{name}: has grad, norm={param.grad.data.norm().item():.4f}")

                del loss, y_pred, y, img, segment, batch, img_batch, y_batch, seg_batch

            epoch_train_loss = running_loss / len(train_loader)
            logging.info('fold %d, epoch %d : loss : %03f' %
                         (fold_num, epoch_num, running_loss/len(train_loader)))

            writer.add_scalar('Labeled_loss/loss', running_loss/len(train_loader), epoch_num)
            train_loss.append(epoch_train_loss)
            scheduler.step()

            # validate!!!!!!
            if epoch_num % 1 == 0:
                model.eval()
                valid_loss, score = validation(model, val_loader, device, weighted_class, permute_orientation, if_add_t1) #
                val_loss.append(valid_loss)
                # scheduler.step(score)

                if score > best_score:
                    best_score = score
                    save_mode_path = os.path.join(fold_path, 'iter_{}_AP_{}.pth'.format(epoch_num, best_score))
                    save_best_path = os.path.join(fold_path, '{}_best_model.pth'.format(args.model))
                    state_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    # torch.save(state_cpu, save_mode_path)
                    torch.save(state_cpu, save_best_path)
                    logging.info("save best model to {}".format(save_mode_path))
                writer.add_scalar('Var_AP/AP', score, epoch_num)
                writer.add_scalar('Var_AP/Best_AP', best_score, epoch_num)
                model.train()

                # loss graph updates every epoch instead of every fold
                plot_and_save_losses(train_loss, val_loss,
                                     os.path.join(fold_path, 'fold_{}_{}_loss_graph.png'.format(fold_num, args.model)))

        fold_scores.append(best_score)
        fold_scores_np = np.asarray(fold_scores)
        mean_score = fold_scores_np.mean()
        std_score = fold_scores_np.std()





        # deal with the 5 fold validation

    writer.close()

    with open(snapshot_path + '/total fold scores.txt', 'w') as f:
        f.write('fold scors for each fold: {} \n'.format(fold_scores))
        f.write(f"Mean fold score: {mean_score:.4f}\n")
        f.write(f"Std fold score:  {std_score:.4f}\n")



