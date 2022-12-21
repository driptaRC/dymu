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
from utils.hypervolume import HyperVolume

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

def get_non_uniformity(prefs, losses):
    unnorm_losses = prefs * losses
    norm_losses = unnorm_losses/torch.sum(unnorm_losses,1).unsqueeze(1)
    uniform = torch.ones_like(norm_losses)/losses.shape[1]
    res = (norm_losses*(norm_losses.log() - uniform.log())).sum(dim=1)
    return res

def get_preferences(num_prefs=20, num_tasks=3, alpha=1.0):
    params = tuple([alpha]*num_tasks)
    prefs = []
    for i in range(num_prefs):
        ray = np.random.dirichlet(params, 1).astype(np.float32).flatten()
        prefs.append(ray)
    prefs = np.array(prefs)
    return prefs

def main(args):
    tasks = ['semseg','normals','depth']
    task_idx = {task:i for i,task in enumerate(tasks)}
    
    set_seed(args.seed)
    device = get_device(args.no_cuda)
    
    # data
    val_transforms = get_val_transforms()
    test_dataset = NYUD_MT(split='val', do_depth=True, do_semseg=True, do_normals=True, transform=val_transforms)
    testloader = DataLoader(test_dataset, batch_size=1, shuffle=False, drop_last=False, num_workers=4)
    
    loss_fns = {
        'semseg': losses.SoftMaxwithLoss(),
        'normals': losses.NormalsLoss(normalize=True, size_average=True),
        'depth': losses.DepthLoss()
    }
       
    task_w = {
        'semseg': 1.,
        'normals': 10.,
        'depth': 3.
    }
    
    # hypernet
    state_dict = torch.load(args.hypernet_edge_path)
    state_dict = state_dict['state_dict']
    hypernet_edge = HyperNetEdge()
    hypernet_edge.to(device)
    hypernet_edge.load_state_dict(state_dict)
    hypernet_edge.eval()
    for param in hypernet_edge.parameters():
        param.requires_grad = False    
    
    state_dict = torch.load(args.hypernet_weight_path)
    state_dict = state_dict['state_dict']
    hypernet_weight = HyperNetWeight(preference_dim=len(tasks)+1, num_chunks=args.num_chunks, num_ws=args.num_ws)
    hypernet_weight.to(device)
    hypernet_weight.load_state_dict(state_dict)
    hypernet_weight.eval()
    for param in hypernet_weight.parameters():
        param.requires_grad = False
    
    supernet = TargetNet(tasks=tasks, use_weights=args.use_weights, weights_path=args.supernet_path)   
    

    # prefs
    prefs = get_preferences(args.num_prefs, 3, args.alpha)
    choices = np.array([0.0, 0.33, 0.66, 1.0])
    
    # evaluation
    results = []
    for idx_c in range(len(choices)):
        front = []
        losses_all = np.zeros((args.num_prefs, len(tasks)))
        pref_iter = trange(args.num_prefs)
        for idx in pref_iter:
            c = np.array([choices[idx_c]])
            ray = np.concatenate((prefs[idx,:],c))
            ray = torch.tensor(ray).float().cuda()
            N_pref = {task:0 for task in tasks}
            losses_pref = {task:0 for task in tasks}
            for jdx, batch in enumerate(testloader):
                x = batch['image'].to(device)
                y = {task: batch[task].to(device) for task in tasks}

                logits = hypernet_edge(ray)
                W = [torch.eye(len(tasks)) for _ in range(18)]
                for i in range(1,18):
                    W[i] = torch.nn.functional.one_hot(torch.argmax(logits[f'logits_{i}'].squeeze(0), dim=1),len(tasks))
                weights = hypernet_weight(ray)
                pred = supernet(x, W, weights)
                
                for i_task, task in enumerate(tasks):
                    uniq = torch.unique(y[task])
                    if len(uniq) == 1 and uniq[0] == 255:
                        continue
                    N_pref[task] += 1
                    loss = loss_fns[task](pred[task],y[task])
                    losses_pref[task] += task_w[task]*loss.item()
                pref_iter.set_description(f'{idx_c+1}/{len(choices)} choices | {jdx+1}/{len(testloader)} images tested')
            
            for kdx, task in enumerate(tasks):
                losses_pref[task] = losses_pref[task]/N_pref[task]
                losses_all[idx,kdx] = losses_pref[task]
            front.append([losses_pref[task] for task in tasks])
    
        referencePoint = [4, 4, 4]
        hv = HyperVolume(referencePoint)
        val = hv.compute(front) 
        
        prefs_ = torch.from_numpy(prefs)
        losses_ = torch.from_numpy(losses_all)    
        non_uniformity = get_non_uniformity(prefs_,losses_)    
        uniformity = 1 - non_uniformity
        
        results.append({'c':choices[idx_c], 'hv':val, 'uni':uniformity.mean().item()})
        print(results[-1])
    
        outfile = Path(args.out_dir) / f'results.json'
        with open(outfile, 'w') as file:
            json.dump(results, file)
        
if __name__=='__main__':
    parser = argparse.ArgumentParser(description='hypervolume eval')  
    parser.add_argument('--tasks', nargs='+', default=['semseg','human_parts','sal'])
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='train on gpu')
    parser.add_argument('--alpha', type=float, default=1.0, help='alpha dirichlet')
    parser.add_argument('--supernet-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet/checkpoint_199.pth', help='supernet weights path')
    parser.add_argument('--hypernet-weight-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/hard_act_0.01_inact_0.1_thresh_0.2_alpha_0.2/adapter_chunks_1_ws_57_alpha_0.2/checkpoint_30000.pth', help='hypernet edge path')
    parser.add_argument('--hypernet-edge-path', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/hard_act_0.01_inact_0.1_thresh_0.2_alpha_0.2/checkpoint_30000.pth', help='hypernet edge path')
    parser.add_argument('--out-dir', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/hypernet/hard_act_0.01_inact_0.1_thresh_0.2_alpha_0.2/adapter_chunks_1_ws_57_alpha_0.2/', help='out-dir')
    parser.add_argument('--num-prefs', type=int, default=20, help='number of preference vectors')
    parser.add_argument('--num-chunks', type=int, default=1, help='num. chunks')
    parser.add_argument('--num-ws', type=int, default=57, help='num. ws')
    parser.add_argument('--use-weights', nargs='+', type=bool, default=[True]*18)

    args = parser.parse_args()
    
    main(args)  
