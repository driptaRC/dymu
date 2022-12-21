import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import interpolate

from data.nyud import NYUD_MT
from utils.custom_collate import collate_mil
from utils.utils import get_train_transforms, get_output, get_val_transforms, set_seed, get_device
from torch.utils.data import DataLoader
from models.nets import NYU_ResNet34, HyperNetEdge
from loss_utils import get_loss_masked_resnet
import losses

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

def get_pref(alpha, max_w=10.):
    params = tuple([alpha]*3)
    ray = np.random.dirichlet(params, 1).astype(np.float32).flatten()
    c = np.random.uniform(size=(1,)).astype(np.float32)
    w = max_w*c[0]
    ray = np.concatenate((ray,c))
    return ray, w

def train(args):
    set_seed(args.seed)
    device = get_device(args.no_cuda)
    alpha = args.alpha
    
    ## out dir
    soft = 'soft' if args.soft else 'hard'
    out = f'{soft}_act_{args.lmbda_act}_inact_{args.lmbda_inact}_thresh_{args.thresh}_alpha_{alpha}'
    out_dir = Path(args.out_dir) / out
    out_dir.mkdir(parents=True, exist_ok=True)
    print(out_dir)
    
    tasks = ['semseg','normals','depth']

    ## task relationships from RSA
    task_rel = np.array([
       [1.        , 0.07197388, 0.30650411],
       [0.19139522, 1.        , 0.01171357],
       [0.40228592, 0.02535257, 1.        ]
    ])   
    
    ## usage choices
    max_w = args.max_w
    
    ## models
    state_dict = torch.load(args.supernet_path)
    state_dict = state_dict['state_dict']
    supernet = NYU_ResNet34()
    supernet.to(device)
    supernet.load_state_dict(state_dict)
    supernet.eval()
    for param in supernet.parameters():
        param.requires_grad = False    
        
    hypernet = HyperNetEdge()
    hypernet.to(device)
    optimizer = torch.optim.Adam(hypernet.parameters(), lr=args.lr, weight_decay=0*5*1e-4)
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
    
    ## training
    tb_writer = SummaryWriter(out_dir)
    train_iter = trange(args.n_iters)
    batch_enumerator = enumerate(trainloader)
    
    temp = args.init_temp
    hard = not args.soft
   
    for step in train_iter:
        batch_idx, batch = next(batch_enumerator)
        
        x = batch['image'].to(device)
        y = {task:batch[task].to(device) for task in tasks}
        
        ray, w = get_pref(alpha, max_w)
        ray = torch.from_numpy(ray).to(device)
        
        ## train
        optimizer.zero_grad()
                
        logits = hypernet(ray)
        W = [torch.eye(len(tasks)) for _ in range(18)]
        for i in range(1,18):
            W[i] = nn.functional.gumbel_softmax(logits[f'logits_{i}'], tau=temp, hard=hard).squeeze(0)
        
        loss_task, loss_act, loss_inact = get_loss_masked_resnet(ray=ray[:-1], thresh=args.thresh, supernet=supernet, 
                                                                 path=W, x=x, y=y, losses=loss_fns, tasks=tasks,
                                                                 corr=task_rel)
        loss = loss_task + args.lmbda_act*w*loss_act + args.lmbda_inact*loss_inact
        
        loss.backward()
        optimizer.step()
        scheduler.step()
        
        if step%args.decay_temp_freq==0 and step>0:
            temp = temp*args.decay_temp_rate  
            
        train_iter.set_description(f'loss: {loss.item():.3f}, task: {loss_task.item():.3f}, active: {args.lmbda_act*loss_act:.3f}, inactive: {args.lmbda_inact*loss_inact:.3f} | temp: {temp:.3f} lr: {scheduler.get_last_lr()}')
        
        tb_writer.add_scalar('loss', loss.item(), step)
        tb_writer.add_scalar('loss_task', loss_task.item(), step)
        tb_writer.add_scalar('loss_act', loss_act, step)
        tb_writer.add_scalar('loss_inact', loss_inact, step)
        
        if batch_idx == len(trainloader) - 1:
            batch_enumerator = enumerate(trainloader)

        if step%2000 == 0:
            checkpoint = {
                'state_dict': hypernet.state_dict(),
                'step': step,
                'optimizer': optimizer.state_dict(),
                'temp': temp,
                'scheduler': scheduler
            }
            torch.save(checkpoint, out_dir / 'checkpoint_{}.pth'.format(step))

    checkpoint = {
        'state_dict': hypernet.state_dict(),
        'step': step,
        'optimizer': optimizer.state_dict(),
        'temp': temp,
        'scheduler': scheduler
    }
    torch.save(checkpoint, out_dir / 'checkpoint_{}.pth'.format(step+1))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NYU-arch-hypernet')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='train on gpu')
    parser.add_argument('--batch-size', type=int, default=16, help='batch size')
    parser.add_argument('--supernet-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet/checkpoint_199.pth', help='supernet weights path')
    # training
    parser.add_argument('--n-iters', type=int, default=30000, help='num. iterations')    
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--decay-lr-freq', type=float, default=13500, help='learning rate decay frequency')
    parser.add_argument('--max-w', type=float, default=10., help='max weighting of active loss')
    parser.add_argument('--decay-lr-rate', type=float, default=0.3, help='learning rate decay')
    parser.add_argument('--init-temp', type=float, default=5., help='initial temp.')
    parser.add_argument('--decay-temp-freq', type=float, default=300, help='temp. decay frequency')
    parser.add_argument('--decay-temp-rate', type=float, default=0.965, help='temp. decay')
    parser.add_argument('--lmbda_inact', type=float, default=0.1, help='weight on inactive loss')
    parser.add_argument('--lmbda_act', type=float, default=0.05, help='weight on active loss')
    parser.add_argument('--thresh', type=float, default=0.2, help='threshold')
    parser.add_argument('--alpha', type=float, default=0.2, help='dirichlet alpha')
    parser.add_argument('--soft', action='store_true', default=False, help='soft sampling')
    # output
    parser.add_argument('--out-dir', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/', help='outputs dir')   
    
    args = parser.parse_args()
    
    train(args)