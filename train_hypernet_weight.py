import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import interpolate

from data.nyud import NYUD_MT
from utils.custom_collate import collate_mil
from utils.utils import get_train_transforms, get_output, get_val_transforms, set_seed, get_device
from torch.utils.data import DataLoader
from models.nets import NYU_ResNet34, HyperNetEdge, HyperNetWeight, TargetNet
import losses
import evaluation

from tqdm import trange
from tensorboardX import SummaryWriter
from pathlib import Path
import json
import os
from collections import defaultdict
import argparse
import random
import numpy as np
import itertools
import imageio
import scipy.io as sio
import cv2


def get_pref(alpha):
    params = tuple([alpha]*3)
    ray = np.random.dirichlet(params, 1).astype(np.float32).flatten()
    c = np.random.uniform(size=(1,)).astype(np.float32)
    ray = np.concatenate((ray,c))
    return ray

def train(args):
    set_seed(args.seed)
    device = get_device(args.no_cuda)
    alpha = args.alpha
    
    ## out dir
    out_dir = Path(args.out_dir) / f'adapter_chunks_{args.num_chunks}_ws_{args.num_ws}_alpha_{args.alpha}'
    out_dir.mkdir(parents=True, exist_ok=True)
    print(out_dir)
    
    ## models
    tasks = ['semseg','normals','depth']
  
    state_dict = torch.load(args.hypernet_edge_path)
    state_dict = state_dict['state_dict']
    hypernet_edge = HyperNetEdge()
    hypernet_edge.to(device)
    hypernet_edge.load_state_dict(state_dict)
    hypernet_edge.eval()
    for param in hypernet_edge.parameters():
        param.requires_grad = False    
        
    hypernet_weight = HyperNetWeight(preference_dim=len(tasks)+1, num_chunks=args.num_chunks, num_ws=args.num_ws)
    hypernet_weight.to(device)
    supernet = TargetNet(tasks=tasks, use_weights = args.use_weights, weights_path=args.supernet_path)    
    
    optimizer = torch.optim.Adam(hypernet_weight.parameters(), lr=args.lr, weight_decay=0*5*1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_lr_freq, gamma=args.decay_lr_rate)
    
    ## data
    train_transforms = get_train_transforms()

    train_dataset = NYUD_MT(split='train', do_depth=True, do_semseg=True, do_normals=True, transform=train_transforms)
    trainloader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, drop_last=True, num_workers=4, collate_fn=collate_mil)

    ## loss    
    loss_fns = {
        'semseg': losses.SoftMaxwithLoss(),
        'normals': losses.NormalsLoss(normalize=True, size_average=True),
        'depth': losses.DepthLoss()
    }
        
    task_w = {
        'semseg':1.,
        'normals':10.,
        'depth':3.
    }  
    
    tb_writer = SummaryWriter(out_dir)
    train_iter = trange(args.n_iters)
    batch_enumerator = enumerate(trainloader)
   
    for step in train_iter:
        batch_idx, batch = next(batch_enumerator)
        
        x = batch['image'].to(device)
        y = {task:batch[task].to(device) for task in tasks}
        
        ray = get_pref(alpha)
        ray = torch.from_numpy(ray).to(device)
        
        ## train
        optimizer.zero_grad()
        
        logits = hypernet_edge(ray)
        W = [torch.eye(len(tasks)) for _ in range(18)]
        for i in range(1,18):
            W[i] = nn.functional.one_hot(torch.argmax(logits[f'logits_{i}'].squeeze(0), dim=1),len(tasks))
            
        weights = hypernet_weight(ray)
        
        loss_task = 0.
        pred = supernet(x, W, weights)
        for idx, task in enumerate(tasks):
            loss_i = loss_fns[task](pred[task],y[task])
            uniq = torch.unique(y[task])
            if len(uniq) == 1 and uniq[0] == 255:
                continue
            loss_task += ray[idx]*task_w[task]*loss_i 
            
        loss_task.backward()
        optimizer.step()
        scheduler.step()  
            
        train_iter.set_description(f'loss: {loss_task.item():.3f}| lr: {scheduler.get_last_lr()}')
        
        tb_writer.add_scalar('loss_task', loss_task.item(), step)
        
        if batch_idx == len(trainloader) - 1:
            batch_enumerator = enumerate(trainloader)

        if step%2000 == 0:
            checkpoint = {
                'state_dict': hypernet_weight.state_dict(),
                'step': step,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler
            }
            torch.save(checkpoint, out_dir / 'checkpoint_{}.pth'.format(step))

    checkpoint = {
        'state_dict': hypernet_weight.state_dict(),
        'step': step,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler
    }
    torch.save(checkpoint, out_dir / 'checkpoint_{}.pth'.format(step+1))

    
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NYU-weight-hypernet')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='train on gpu')
    # data
    parser.add_argument('--batch-size', type=int, default=16, help='batch size')
    parser.add_argument('--supernet-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet/checkpoint_199.pth', help='supernet weights path')
    parser.add_argument('--hypernet-edge-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/hard_act_0.01_inact_0.1_thresh_0.2_alpha_0.2/checkpoint_30000.pth', help='hypernet weights path')
    # training
    parser.add_argument('--n-iters', type=int, default=30000, help='num. iterations')
    parser.add_argument('--num-chunks', type=int, default=1, help='num. chunks')
    parser.add_argument('--num-ws', type=int, default=57, help='num. ws')
    parser.add_argument('--use-weights', nargs='+', type=bool, default=[True]*18)
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--decay-lr-freq', type=float, default=14000, help='learning rate decay frequency')
    parser.add_argument('--decay-lr-rate', type=float, default=0.3, help='learning rate decay')
    parser.add_argument('--alpha', type=float, default=0.2, help='dirichlet param')
    # output
    parser.add_argument('--out-dir', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/hard_act_0.01_inact_0.1_thresh_0.2_alpha_0.2/', help='out-dir') 

    args = parser.parse_args()
    
    train(args)