import numpy as np
import torch
import torch.nn as nn

def get_loss_masked_resnet(ray, thresh, supernet, path, x, y, losses, tasks, corr):
    task_w = {
        'semseg':1.,
        'normals':10.,
        'depth':3.
    }  
    task_to_idx = {
        'semseg':0,
        'normals':1,
        'depth':2
    }  
    ## get active/inactive tasks
    pref = np.array(ray.tolist())
    pref_t = (pref > thresh)*1.
    active_idx = np.nonzero(pref_t)
    active_idx = active_idx[0].tolist()
    inactive_idx = list(set([i for i in range(len(tasks))]) - set(active_idx))
   
    probs_use = [torch.zeros(3,) for _ in range(18)]
    probs_use[-1] = torch.ones(3,)
    for l in range(16,-1,-1):    
        for i in range(3):
            p = 1.
            for j in range(3):
                p = p*(1 - path[l+1][j,i]*probs_use[l+1][j])
            probs_use[l][i] = (1-p)    
    
    ## loss task
    loss_task = 0.
    loss_all = []
    pred = supernet(x, path)
    for idx, task in enumerate(tasks):
        loss_i = losses[task](pred[task],y[task])
        loss_all.append(task_w[task]*loss_i)
        uniq = torch.unique(y[task])
        if len(uniq) == 1 and uniq[0] == 255:
            continue
        loss_task += pref[idx]*task_w[task]*loss_i  
    
    ## loss active
    loss_act = 0.
    if len(active_idx) > 1:
        for i in active_idx:
            loss_i = 0.
            for j in active_idx:
                if i==j:
                    continue
                loss_ij = 0.
                t_i = task_to_idx[tasks[i]]
                t_j = task_to_idx[tasks[j]]                
                for l in range(1,17):
                    w = (17-l)/17
#                     w = 1.
                    alpha_1 = path[l][i,:]
                    alpha_2 = path[l][j,:]
                    loss_i += probs_use[l][i]*probs_use[l][j]*corr[t_i,t_j]*w*torch.norm(alpha_1-alpha_2)
#                     loss_i += probs_use[l][i]*probs_use[l][j]*w*torch.norm(alpha_1-alpha_2)
            loss_act += loss_i
        
    ## loss inactive
    loss_inact = 0.  
    if len(active_idx) > 1:
        for i in inactive_idx:
            loss_i = []
            for j in active_idx:
                loss_ij = 0.
                for l in range(1,17):
                    alpha_1 = path[l][i,:]
                    alpha_2 = path[l][j,:]
                    loss_ij += torch.norm(alpha_1-alpha_2)
                loss_i.append(loss_ij)
            loss_i = torch.stack(loss_i) 
            loss_inact += torch.min(loss_i)
        
    return loss_task, loss_act, loss_inact

def get_loss_masked_mobilenet(ray, thresh, supernet, path, x, y, losses, tasks, corr):
    task_w = {
        'semseg':1.,
        'normals':10.,
        'depth':3.
    }  
    task_to_idx = {
        'semseg':0,
        'normals':1,
        'depth':2
    }  
    ## get active/inactive tasks
    pref = np.array(ray.tolist())
    pref_t = (pref > thresh)*1.
    active_idx = np.nonzero(pref_t)
    active_idx = active_idx[0].tolist()
    inactive_idx = list(set([i for i in range(len(tasks))]) - set(active_idx))
   
    probs_use = [torch.zeros(3,) for _ in range(19)]
    probs_use[-1] = torch.ones(3,)
    for l in range(17,-1,-1):    
        for i in range(3):
            p = 1.
            for j in range(3):
                p = p*(1 - path[l+1][j,i]*probs_use[l+1][j])
            probs_use[l][i] = (1-p)    
    
    ## loss task
    loss_task = 0.
    loss_all = []
    pred = supernet(x, path)
    for idx, task in enumerate(tasks):
        loss_i = losses[task](pred[task],y[task])
        loss_all.append(task_w[task]*loss_i)
        uniq = torch.unique(y[task])
        if len(uniq) == 1 and uniq[0] == 255:
            continue
        loss_task += pref[idx]*task_w[task]*loss_i  
    
    ## loss active
    loss_act = 0.
    if len(active_idx) > 1:
        for i in active_idx:
            loss_i = 0.
            for j in active_idx:
                if i==j:
                    continue
                loss_ij = 0.
                t_i = task_to_idx[tasks[i]]
                t_j = task_to_idx[tasks[j]]                
                for l in range(1,19):
                    w = (19-l)/19
                    alpha_1 = path[l][i,:]
                    alpha_2 = path[l][j,:]
                    loss_i += probs_use[l][i]*probs_use[l][j]*corr[t_i,t_j]*w*torch.norm(alpha_1-alpha_2)
            loss_act += loss_i
        
    ## loss inactive
    loss_inact = 0.      
    for i in inactive_idx:
        loss_i = []
        for j in active_idx:
            loss_ij = 0.
            for l in range(1,19):
                alpha_1 = path[l][i,:]
                alpha_2 = path[l][j,:]
                loss_ij += torch.norm(alpha_1-alpha_2)
            loss_i.append(loss_ij)
        loss_i = torch.stack(loss_i) 
        loss_inact += torch.min(loss_i)
        
    return loss_task, loss_act, loss_inact