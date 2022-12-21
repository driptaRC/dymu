import torch
from torch.nn.functional import interpolate

from tqdm import trange
from tensorboardX import SummaryWriter
from pathlib import Path
import json
import os
import argparse
import imageio
import scipy.io as sio
import numpy as np
import cv2

from data.nyud import NYUD_MT
from utils.custom_collate import collate_mil
from utils.utils import get_train_transforms, get_output, get_val_transforms, set_seed, get_device
from torch.utils.data import DataLoader
from models.nets import NYU_ResNet34
import losses
import evaluation

def get_branched_route():
    L = 19
    n = 3
    full = torch.ones((n,))
    W = [torch.diag(full) for _ in range(L)]
    return W

def trainer(model, route, x, y, tasks, task_w, loss_fns, optimizer, device):
    optimizer.zero_grad()
    pred = model(x, route)
    loss = 0.
    loss_all = torch.zeros((len(tasks),))
    for idx, task in enumerate(tasks):
        uniq = torch.unique(y[task])
        if len(uniq) == 1 and uniq[0] == 255:
            continue
        d = 1.
        if task_w is not None:
            d = task_w[idx]
        loss_i = loss_fns[idx](pred[task],y[task])
        loss_all[idx] = loss_i.item()
        loss += d*loss_i
    loss.backward()
    optimizer.step()
    
    return loss.item(), loss_all

def main(args):

    set_seed(args.seed)
    device = get_device(args.no_cuda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = ['semseg','normals','depth']
    evals = {'semseg': evaluation.eval_semseg,
             'normals': evaluation.eval_normals,
             'depth': evaluation.eval_depth
    }
    task_w = [1., 10., 3.]
    
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()

    train_dataset = NYUD_MT(split='train', do_depth=True, do_semseg=True, do_normals=True, transform=train_transforms)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                              shuffle=True, drop_last=True, num_workers=4, collate_fn=collate_mil)

    test_dataset_save = NYUD_MT(split='val', do_depth=True, do_semseg=True, do_normals=True, transform=val_transforms)
    testloader_save = DataLoader(test_dataset_save, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=4)
    test_dataset_eval = NYUD_MT(split='val', do_depth=True, do_semseg=True, do_normals=True, transform=None)

    model = NYU_ResNet34()
    model.to(device)

    loss1 = losses.SoftMaxwithLoss()
    loss2 = losses.NormalsLoss(normalize=True, size_average=True)
    loss3 = losses.DepthLoss()
    loss_fns = [loss1, loss2, loss3]
    

    route = get_branched_route()
    
    tb_writer = SummaryWriter(out_dir)

    epoch_iter = trange(args.n_epochs)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.mom, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda ep: (1 - float(ep) / args.n_epochs) ** 0.9)

    global_step = 0
    for epoch in epoch_iter:
        for idx, batch in enumerate(train_loader):
            x = batch['image'].to(device)
            y = {task:batch[task].to(device) for task in tasks}

            loss, l = trainer(model, route, x, y, tasks, task_w, loss_fns, optimizer, device)

            epoch_iter.set_description(
                    f"total weighted loss: {loss:.3f}, "
                    f"loss {tasks[0]}: {l[0]:.3f}, "
                    f"loss {tasks[1]}: {l[1]:.3f}, "
                    f"loss {tasks[2]}: {l[2]:.3f}")

            tb_writer.add_scalar('loss', loss, global_step)
            for idx_task, task in enumerate(tasks):
                tb_writer.add_scalar(f'loss_{task}', l[idx_task], global_step)
            global_step += 1

        scheduler.step()
        if epoch%10 == 0:
            checkpoint = {
                'state_dict': model.state_dict(),
                'epoch': epoch,
                'optimizer': optimizer.state_dict(),
            }
            torch.save(checkpoint, Path(out_dir) / 'checkpoint_{}.pth'.format(epoch))  
    checkpoint = {
        'state_dict': model.state_dict(),
        'epoch': epoch,
        'optimizer': optimizer.state_dict(),
    }
    torch.save(checkpoint, Path(out_dir) / 'checkpoint_{}.pth'.format(epoch))
    
    tb_writer.close()
    
    # generate results
    INFER_FLAGVALS = {'depth': cv2.INTER_LINEAR, 
                      'semseg': cv2.INTER_NEAREST, 
                      'normals': cv2.INTER_LINEAR
    }
    model.eval()
    print('Testing Network')
    with torch.no_grad():
        for ii, sample in enumerate(testloader_save):
            img, meta = sample['image'], sample['meta']
            inputs = img.to(device)
            outputs = model(inputs, route)
            for task in tasks:
                output = outputs[task]
                save_dir_task = os.path.join(args.out_dir, task)
                if not os.path.exists(save_dir_task):
                    os.makedirs(save_dir_task)  
                    
                output = interpolate(output, size=(inputs.size()[-2], inputs.size()[-1]),
                                         mode='bilinear', align_corners=False)            
                output = get_output(output, task)

                for jj in range(int(inputs.size()[0])):
                    if len(sample[task][jj].unique()) == 1 and sample[task][jj].unique() == 255:
                        continue

                    # Parameters
                    fname = meta['image'][jj]

                    result = cv2.resize(output[jj], dsize=(meta['im_size'][1][jj].item(), meta['im_size'][0][jj].item()),
                                        interpolation=INFER_FLAGVALS[task])
                    if task == 'depth':
                        sio.savemat(os.path.join(save_dir_task, fname + '.mat'), {'depth': result})
                    else:
                        imageio.imwrite(os.path.join(save_dir_task, fname + '.png'), result.astype(np.uint8))
    results = []              
    for task in tasks:
        results.append(evals[task](test_dataset_eval, os.path.join(args.out_dir, task)))
    print(results)
    with open(Path(out_dir) / "results.json", "w") as file:
        json.dump(results, file)     

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='NYUv2-supernet')
    parser.add_argument('--n-epochs', type=int, default=150, help='num. epochs')
    parser.add_argument('--no-cuda', action='store_true', default=False, help='train on gpu')
    parser.add_argument('--share', action='store_true', default=False, help='shared path')
    parser.add_argument('--batch-size', type=int, default=16, help='batch size')
    parser.add_argument('--lr', type=float, default=0.005, help='learning rate')
    parser.add_argument('--wd', type=float, default=1e-4, help='weight decay')
    parser.add_argument('--mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--out-dir', type=str, default='/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet', help='outputs dir')
    parser.add_argument('--seed', type=int, default=0, help='random seed')

    args = parser.parse_args()
    main(args)
