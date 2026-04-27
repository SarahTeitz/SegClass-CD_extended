# check the augs that they don't cause issues because I think they are: create an empty loop

# imports:
import os
import sys
from tqdm import tqdm
from tensorboardX import SummaryWriter
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import logging
import torch
from torch import nn
import pickle
from utilities import plot_and_save_losses, img_tranformations, make_subjects, pad_to_batch_max_collate
from models import FPN_classification
from validation import validation
import torchio as tio

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--gpu', type=str, default='2', help='GPU to use')
parser.add_argument('--batch_size', type=int, default=1, help='batch_size of data per gpu')
parser.add_argument('--max_epochs', type=int, default=1, help='maximum epochs to train')
args = parser.parse_args()

# path:
img_dir = '/argusdata3/EPIRN/processed_data/mor_t2_coronal_nifty/'
seg_dir = '/argusdata4/ang.a/EPI-IRN/AutoSegmentation'

# load data split and paths
with open('/argusdata4/sarah.teitz/data/classification/ileum_splits_5folds.pkl', 'rb') as f:
    splits = pickle.load(f)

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


batch_size = args.batch_size
max_epochs = args.max_epochs
spacing = [2,2,5.5]  # H, W, D
label_map = {1:0, 3:0, 4:0, 5:0, 6:0, 7:2}
pool_D, pool_H, pool_W = 32,128,128

if __name__ == "__main__":
    # make logger file

    # transforms:
    transform = img_tranformations(spacing=spacing, label_map=label_map)

    # folds:
    for fold_num, fold in enumerate(splits["folds"]):
        if fold_num == 1:
            break

        # Data
        train_ids, train_labels = fold['train']
        val_ids, val_labels = fold['val']

        # Dataset:
        # train_data = MRISegDataset(train_ids, train_labels, img_dir, seg_dir, spacing)
        # val_data = MRISegDataset(val_ids, val_labels, img_dir, seg_dir, spacing)
        train_subjects = make_subjects(train_ids,train_labels, seg_dir)
        val_subjects = make_subjects(val_ids, val_labels, seg_dir)

        train_data = tio.SubjectsDataset(train_subjects, transform=transform)
        val_data = tio.SubjectsDataset(val_subjects, transform=transform)

        # Dataloader:
        # train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=skip_none_collate)
        # val_loader = DataLoader(val_data, batch_size=len(val_data), shuffle=False, num_workers=4, pin_memory=True, collate_fn=skip_none_collate)
        train_loader = tio.SubjectsLoader(train_data, batch_size=batch_size, num_workers=1, pin_memory=True,shuffle=True, collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2', multiples=(128, 128, 16)))
        val_loader = tio.SubjectsLoader(val_data, batch_size=batch_size, num_workers=1, pin_memory=True,shuffle=False, collate_fn=lambda b: pad_to_batch_max_collate(b, ref_key='t2', multiples=(128, 128, 16)))

        iterator = tqdm(range(args.max_epochs), ncols=70)
        print('start looping')
        for epoch_num in iterator:

            for batch_num, batch in enumerate(train_loader):
                if batch_num % 100 == 0:
                    print(batch_num)
                # print(batch_num)
                # batch is a dict of torchio.Tensors
                # img_batch = batch['t2'].permute(0,1,4,2,3)  # shape [B, 1, D, H, W]
                seg_batch = batch['t2_seg'].permute(0,1,4,2,3)  # shape [B, 1, D, H, W]
                # y_batch = batch['class_label']  # shape [B, num_classes]
                unique = torch.unique(seg_batch)
                print(unique)





