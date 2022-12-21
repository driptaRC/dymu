import torch
import torch.nn as nn
import torch.nn.functional as F 
from typing import Type, Any, Callable, Union, List, Optional
from torch import Tensor
import numpy as np

from models.mobilenet import SuperMobileNetV2, RASPP, DeepLabV3PlusDecoder
from models.resnet import SuperResNet34, SuperResNet50, BasicBlock, conv1x1, conv3x3

class NYU(nn.Module):
    def __init__(self):
        super().__init__()
        self.tasks = ['semseg','normals','depth']
        self.TASK_CHANNEL_MAPPING = {
            'semseg': 41,
            'normals': 3,
            'depth': 1
        }
        self.MODEL_URL = 'https://download.pytorch.org/models/mobilenet_v2-b0353104.pth'
        self.encoder = SuperMobileNetV2(self.tasks)
        self.decoder = nn.ModuleDict({
            task: DeepLabV3PlusDecoder(
                in_channels_low=24,
                out_f_classifier=128,
                use_separable=True,
                activation='relu6',
                num_outputs=self.TASK_CHANNEL_MAPPING[task])
            for task in self.tasks})
        init_logits = torch.ones((3,3))
        init_logits /= init_logits.sum(dim=1, keepdim=True) 
        self.D = nn.Parameter(init_logits)

        self._initialize_weights()
        self._load_imagenet_weights()

    def make_out(self, x, D_sampled, idx):
        d = D_sampled[idx]
        out = d[0]*x[0]
        for i in range(1,len(x)):
            out += d[i]*x[i]
        return out

    def forward(self, x, logits=None, tau=1., hard=True):
        input_shape = x.shape[-2:]
        if logits is not None:
            weights_encoder = logits[:-1]
            weights = logits[-1]
            out, out_interm = self.encoder(x, weights_encoder)
        else:
            weights = F.gumbel_softmax(self.D, tau=tau, hard=hard)
            out, out_interm = self.encoder(x, tau=tau, hard=hard)
        o = [self.make_out(out,weights,idx) for idx in range(3)]
        o_interm = [self.make_out(out_interm,weights,idx) for idx in range(3)]
        
        outputs = {}
        for idx in range(3):
            task = self.tasks[idx]
            outputs[task] = self.decoder[task](o[idx], o_interm[idx], input_shape)       
        
        return outputs

    def _initialize_weights(self):
        # weight initialization
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                if 'logits' in name:
                    # initialize final prediction layer with fixed std
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                if m.affine:
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
                    
    def _load_imagenet_weights(self):
        # we are using pretrained weights from torchvision.models:
        source_state_dict = torch.hub.load_state_dict_from_url(
            self.MODEL_URL, progress=False)
        target_state_dict = self.state_dict()

        mapped_state_dict = {}
        for name_trg in target_state_dict:
            if name_trg.startswith('decoder') or name_trg.startswith('encoder.encoder.17'):
                continue  # can't load decoder and ASPP
            if name_trg.startswith('D'):
                continue
            if name_trg.startswith('encoder.stem'):
                name_src = name_trg.replace('encoder.stem.op', 'features.0')
            # this is highly specific to the current naming
            elif name_trg[8:].startswith('encoder'):
                parsed = name_trg[8:].split('.')
                if parsed[2] == 'D':
                    continue
                layer_nr = int(parsed[1])
                chain_nr = int(parsed[5])
                op_nr = int(parsed[7])
                del parsed[2:4]  # remove the path and its index
                parsed[0] = 'features'
                parsed[1] = str(layer_nr + 1)
                parsed[2] = 'conv'
                if chain_nr == 0 or (chain_nr == 1 and layer_nr != 0):
                    parsed[3] = str(chain_nr)
                    del parsed[4]
                else:
                    parsed[3] = str(chain_nr + op_nr)
                    del parsed[4:6]
                name_src = '.'.join(parsed)
            else:
                raise ValueError
            mapped_state_dict[name_trg] = source_state_dict[name_src]
        self.load_state_dict(mapped_state_dict, strict=False)
        
class NYU_ResNet34(nn.Module):
    def __init__(self):
        super().__init__()
        self.tasks = ['semseg','normals','depth']
        self.TASK_CHANNEL_MAPPING = {
            'semseg': 41,
            'normals': 3,
            'depth': 1
        }
        self.MODEL_URL = 'https://download.pytorch.org/models/resnet34-333f7ec4.pth'
        self.encoder = SuperResNet34(self.tasks)
        self.decoder = nn.ModuleDict({
            task: DeepLabV3PlusDecoder(
                in_channels_low=64,
                out_f_classifier=128,
                use_separable=True,
                activation='relu',
                num_outputs=self.TASK_CHANNEL_MAPPING[task])
            for task in self.tasks})
        init_logits = torch.ones((3,3))
        init_logits /= init_logits.sum(dim=1, keepdim=True) 
        self.D = nn.Parameter(init_logits)

        self._initialize_weights()
        self._load_imagenet_weights()
        
    def make_out(self, x, D_sampled, idx):
        d = D_sampled[idx]
        out = d[0]*x[0]
        for i in range(1,len(x)):
            out += d[i]*x[i]
        return out

    def forward(self, x, logits=None, tau=1., hard=True):
        input_shape = x.shape[-2:]
        if logits is not None:
            weights_encoder = logits[:-1]
            weights = logits[-1]
            out, out_interm = self.encoder(x, weights_encoder)
        else:
            weights = F.gumbel_softmax(self.D, tau=tau, hard=hard)
            out, out_interm = self.encoder(x, tau=tau, hard=hard)
        o = [self.make_out(out,weights,idx) for idx in range(3)]
        o_interm = [self.make_out(out_interm,weights,idx) for idx in range(3)]

        outputs = {}
        for idx in range(3):
            task = self.tasks[idx]
            outputs[task] = self.decoder[task](o[idx], o_interm[idx], input_shape)       
        
        return outputs

    def _initialize_weights(self):
        # weight initialization
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                if 'logits' in name:
                    # initialize final prediction layer with fixed std
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                if m.affine:
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
    
    def _load_imagenet_weights(self):
        # we are using pretrained weights from torchvision.models:
        source_state_dict = torch.hub.load_state_dict_from_url(
            self.MODEL_URL, progress=False)
        target_state_dict = self.state_dict()
        
        mapped_state_dict = {}
        mapping = {'0':'1.0', '1':'1.1', '2':'1.2',
                   '3':'2.0', '4':'2.1', '5':'2.2', '6':'2.3',
                   '7':'3.0', '8':'3.1', '9':'3.2', '10':'3.3', '11':'3.4', '12':'3.5',
                   '13':'4.0', '14':'4.1', '15':'4.2'}
        for name_trg in target_state_dict:
            if name_trg.startswith('decoder') or name_trg.startswith('encoder.encoder.16'):
                continue  # can't load decoder and ASPP
            if name_trg.startswith('D'):
                continue
            if name_trg[8:].startswith('conv1'):
                name_src = name_trg.replace('encoder.conv1', 'conv1')
            elif name_trg[8:].startswith('bn1'):
                name_src = name_trg.replace('encoder.bn1', 'bn1')
                parsed = name_src.split('.')
                if parsed[-1] == 'num_batches_tracked':
                    continue
            # this is highly specific to the current naming
            elif name_trg[8:].startswith('encoder'):
                parsed = name_trg[8:].split('.')
                if parsed[2] == 'D':
                    continue
                layer_nr = parsed[1]
                op_1 = parsed[4]
                op_mid = ''
                if op_1 == 'downsample':
                    op_mid =  parsed[5]+'.'
                op_2 = parsed[-1]
                if op_2 == 'num_batches_tracked':
                    continue
                name_src = 'layer'+mapping[layer_nr]+'.'+op_1+'.'+op_mid+op_2
            else:
                raise ValueError
            mapped_state_dict[name_trg] = source_state_dict[name_src]
        self.load_state_dict(mapped_state_dict, strict=False)
        
class HyperNetEdge(nn.Module):
    def __init__(self, pref_embedding_dim=32, hidden_dim=100):
        super().__init__()
        self.pref_embedding_dim = pref_embedding_dim
        self.preference_embedding_matrix = nn.Embedding(num_embeddings=4, embedding_dim=pref_embedding_dim)      
        self.fc = nn.Sequential(
            nn.Linear(pref_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )
#         torch.nn.init.normal_(self.preference_embedding_matrix.weight, mean=0., std=0.1)
        
        for i in range(17):
            setattr(self, f"layer_{i+1}", nn.Linear(hidden_dim, 9)) 
    
    def forward(self, preference):
        out_dict = {}
        x = torch.zeros((self.pref_embedding_dim, ), device=preference.device)
        for i, pref in enumerate(preference):
            x += self.preference_embedding_matrix(torch.tensor([i], device=preference.device)).squeeze(0) * pref
        x = self.fc(x)
        for j in range(17):
            logits = getattr(self, f"layer_{j+1}")(x)
            out_dict[f"logits_{j+1}"] = logits.reshape((3,3))
        return out_dict
    
    
class HyperNetEdgeM(nn.Module):
    def __init__(self, pref_embedding_dim=32, hidden_dim=100):
        super().__init__()
        self.pref_embedding_dim = pref_embedding_dim
        self.preference_embedding_matrix = nn.Embedding(num_embeddings=4, embedding_dim=pref_embedding_dim)      
        self.fc = nn.Sequential(
            nn.Linear(pref_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim)
        )
#         torch.nn.init.normal_(self.preference_embedding_matrix.weight, mean=0., std=0.1)
        
        for i in range(18):
            setattr(self, f"layer_{i+1}", nn.Linear(hidden_dim, 9)) 
    
    def forward(self, preference):
        out_dict = {}
        x = torch.zeros((self.pref_embedding_dim, ), device=preference.device)
        for i, pref in enumerate(preference):
            x += self.preference_embedding_matrix(torch.tensor([i], device=preference.device)).squeeze(0) * pref
        x = self.fc(x)
        for j in range(18):
            logits = getattr(self, f"layer_{j+1}")(x)
            out_dict[f"logits_{j+1}"] = logits.reshape((3,3))
        return out_dict
    

class HyperNetWeight(nn.Module):
    def __init__(
            self, preference_dim=3, preference_embedding_dim=32, hidden_dim=100,
            num_chunks=3, chunk_embedding_dim=32, num_ws=19, w_dim=1000
    ):
        """
        :param preference_dim: preference vector dimension
        :param preference_embedding_dim: preference embedding dimension
        :param hidden_dim: hidden dimension
        :param num_chunks: number of chunks
        :param chunk_embedding_dim: chunks embedding dimension
        :param num_ws: number of W matrices 
        :param w_dim: row dimension of the W matrices
        :param tasks: tasks considered for training
        """
        super().__init__()
        self.tasks = ['semseg', 'human_parts', 'sal']
        self.preference_embedding_dim = preference_embedding_dim
        self.num_chunks = num_chunks
        self.num_tasks = len(self.tasks)
        
        self.chunk_embedding_matrix = nn.Embedding(num_embeddings=num_chunks, embedding_dim=chunk_embedding_dim)
        self.preference_embedding_matrix = nn.Embedding(
            num_embeddings=preference_dim, embedding_dim=preference_embedding_dim
        )

        self.fc = nn.Sequential(
            nn.Linear(preference_embedding_dim + chunk_embedding_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        list_ws = [self._init_w((w_dim, hidden_dim)) for _ in range(num_ws)]
        self.ws = nn.ParameterList(list_ws)

        # initialization
        torch.nn.init.normal_(self.preference_embedding_matrix.weight, mean=0., std=0.1)
        torch.nn.init.normal_(self.chunk_embedding_matrix.weight, mean=0., std=0.1)
        for w in self.ws:
            torch.nn.init.normal_(w, mean=0., std=0.001)

        self.layer_to_shape = self._get_layers()

    def _init_w(self, shapes):
        return nn.Parameter(torch.randn(shapes), requires_grad=True)

    def _get_layers(self):
        from models.config import get_config
        return get_config()

    def forward(self, preference):
        # preference embedding
        pref_embedding = torch.zeros((self.preference_embedding_dim, ), device=preference.device)
        for i, pref in enumerate(preference):
            pref_embedding += self.preference_embedding_matrix(
                torch.tensor([i], device=preference.device)
            ).squeeze(0) * pref
        # chunk embedding
        weights = []
        for chunk_id in range(self.num_chunks):
            chunk_embedding = self.chunk_embedding_matrix(torch.tensor([chunk_id], device=preference.device)).squeeze(0)
            # input to fc
            input_embedding = torch.cat((pref_embedding, chunk_embedding)).unsqueeze(0)
            # hidden representation
            rep = self.fc(input_embedding)

            weights.append(torch.cat([F.linear(rep, weight=w) for w in self.ws], dim=1))

        weight_vector = torch.cat(weights, dim=1).squeeze(0)

        out_dict = dict()
        position = 0
        for name, shapes in self.layer_to_shape.items():
            if len(shapes) > 1:
                continue
            elif name.endswith('running_mean') or name.endswith('running_var'):
                continue
            else:
                out_dict[name] = weight_vector[position:position+shapes.numel()].reshape(shapes)
                position += shapes.numel()
        return out_dict
    
class TargetNet(nn.Module):

    def __init__(self, 
        tasks = ['semseg', 'normals', 'depth'],
        weights_path = '/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet_resnet34/checkpoint_199.pth',
        use_weights = [False]*18
    ):
        super().__init__()
        self.tasks = tasks 
        self.num_tasks = len(tasks)
        self.supernet = NYU_ResNet34()
        state_dict = torch.load(weights_path)
        state_dict = state_dict['state_dict']
        self.supernet.load_state_dict(state_dict)
        self.supernet.cuda()
        self.weights = self.supernet.state_dict()
        self.flags = use_weights
        
    def forward(self, x, paths, weights=None):
        input_shape = x.shape[-2:]

        if weights is None:
            self.supernet.eval()
            out = self.supernet(x, paths)
            return out

        x = self.forward_init(x)
        x = [x for _ in range(self.num_tasks)]   

        x = self.forward_block(x, paths, weights, 0, self.flags[0])
        x = self.forward_block(x, paths, weights, 1, self.flags[1])  
        x = self.forward_block(x, paths, weights, 2, self.flags[2])  
        x_interm = [t_feat.clone() for t_feat in x]
        x = self.forward_block(x, paths, weights, 3, self.flags[3])  
        x = self.forward_block(x, paths, weights, 4, self.flags[4])  
        x = self.forward_block(x, paths, weights, 5, self.flags[5])  
        x = self.forward_block(x, paths, weights, 6, self.flags[6])  
        x = self.forward_block(x, paths, weights, 7, self.flags[7])  
        x = self.forward_block(x, paths, weights, 8, self.flags[8])  
        x = self.forward_block(x, paths, weights, 9, self.flags[9])  
        x = self.forward_block(x, paths, weights, 10, self.flags[10])  
        x = self.forward_block(x, paths, weights, 11, self.flags[11])     
        x = self.forward_block(x, paths, weights, 12, self.flags[12])
        x = self.forward_block(x, paths, weights, 13, self.flags[13])
        x = self.forward_block(x, paths, weights, 14, self.flags[14])
        x = self.forward_block(x, paths, weights, 15, self.flags[15])
        
        x = self.forward_raspp(x, paths, weights, self.flags[16])

        x = self.forward_decoder(x, x_interm, paths, weights, input_shape, self.flags[17])

        return x
    
    def make_out(self, x, paths, idx):
        d = paths[idx,:]
        out = d[0]*x[0]
        for i in range(1,len(x)):
            out += d[i]*x[i]
        return out
    
    def forward_init(self, x):
        """Before blocks
        """
        device = x.device
        x = F.conv2d(x, self.weights['encoder.conv1.weight'], stride=2, padding=3)
        x = F.batch_norm(
            x,
            self.weights['encoder.bn1.running_mean'],
            self.weights['encoder.bn1.running_var'],
            self.weights['encoder.bn1.weight'],
            self.weights['encoder.bn1.bias'],
            training=False
        )
        x = F.relu(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1, dilation=1)

        return x

    def forward_block(self, x, paths, weights, layer, flag):    
        device = x[0].device
        f = 1.*flag

        x_hat = [self.make_out(x,paths[layer],i) for i in range(self.num_tasks)]
        out = [None for _ in range(self.num_tasks)]
        
        if layer==3 or layer==7 or layer==13:
            for i in range(self.num_tasks):
                o = F.conv2d(x_hat[i], self.weights[f'encoder.encoder.{layer}.blocks.{i}.conv1.weight'], stride=2, padding=1)
                o = F.batch_norm(
                    o,
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.running_mean'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.running_var'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.weight'] + 
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.weight'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.bias'] +
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.bias'],
                    training=False
                )
                o = F.relu(o)
                
                o = F.conv2d(o, self.weights[f'encoder.encoder.{layer}.blocks.{i}.conv2.weight'], padding=1)
                o = F.batch_norm(
                    o,
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.running_mean'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.running_var'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.weight'] + 
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.weight'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.bias'] +
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.bias'],
                    training=False
                )
                
                o_d = F.conv2d(x_hat[i], self.weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.0.weight'], stride=2)
                o_d = F.batch_norm(
                    o_d,
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.running_mean'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.running_var'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.weight'] + 
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.weight'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.bias'] +
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.downsample.1.bias'],
                    training=False
                )
                
                o += o_d
                o = F.relu(o)
                
                out[i] = o 
        
        else:
            for i in range(self.num_tasks):
                o = F.conv2d(x_hat[i], self.weights[f'encoder.encoder.{layer}.blocks.{i}.conv1.weight'], padding=1)
                o = F.batch_norm(
                    o,
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.running_mean'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.running_var'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.weight'] + 
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.weight'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.bias'] +
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn1.bias'],
                    training=False
                )
                o = F.relu(o)
                
                o = F.conv2d(o, self.weights[f'encoder.encoder.{layer}.blocks.{i}.conv2.weight'], padding=1)
                o = F.batch_norm(
                    o,
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.running_mean'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.running_var'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.weight'] + 
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.weight'],
                    self.weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.bias'] +
                    f*weights[f'encoder.encoder.{layer}.blocks.{i}.bn2.bias'],
                    training=False
                )
                
                o += x_hat[i]
                o = F.relu(o)
                
                out[i] = o

        return out
    
    def forward_raspp(self, x, paths, weights, flag):
        device = x[0].device
        f = 1.*flag
        h, w = x[0].size(2), x[0].size(3)
        
        x_hat = [self.make_out(x,paths[16],i) for i in range(self.num_tasks)]        
        out = [None for _ in range(self.num_tasks)]
        
        for i in range(self.num_tasks):
            # Branch 1
            o1 = F.conv2d(x_hat[i], self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.0.weight'], stride=1)

            o1 = F.batch_norm(
                o1,
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.running_mean'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.running_var'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.weight']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.weight'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.bias']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_1.op.1.bias'],
                training=False
            )
            o1 = F.relu6(o1)

            # Branch 2
            o2 = F.adaptive_avg_pool2d(x_hat[i], output_size=(1,1))
            o2 = F.conv2d(o2, self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.0.weight'], stride=1)

            o2 = F.batch_norm(
                o2,
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.running_mean'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.running_var'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.weight']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.weight'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.bias']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_branch_2.1.op.1.bias'],
                training=False
            )
            o2 = F.relu6(o2)
            o2 = F.interpolate(input=o2, size=(h, w), mode='bilinear', align_corners=False)

            # Projection branch
            o = torch.cat([o1, o2], dim=1)

            o = F.conv2d(o, self.weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.0.weight'], stride=1)
           
            o = F.batch_norm(
                o,
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.running_mean'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.running_var'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.weight']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.weight'],
                self.weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.bias']+
                f*weights[f'encoder.encoder.16.blocks.{i}.aspp_projection.op.1.bias'],
                training=False
            )
            o = F.relu6(o)
            out[i] = o

        return out 

    def forward_decoder(self, x, x_interm, paths, weights, input_shape, flag):
        device = x[0].device
        f = 1.*flag
        
        projected_filters = 48
        
        x_hat = [self.make_out(x,paths[17],i) for i in range(self.num_tasks)]
        x_interm_hat = [self.make_out(x_interm,paths[17],i) for i in range(self.num_tasks)]
        
        out = {task:None for task in self.tasks}
        for i,task in enumerate(self.tasks):
            decoder_height, decoder_width = x_interm_hat[0].shape[-2:]
            o = F.interpolate(x_hat[i], size=(decoder_height, decoder_width), mode='bilinear', align_corners=False)
            # low-level reduce
            o_low = F.conv2d(x_interm_hat[i], self.weights[f'decoder.{task}.low_level_reduce.op.0.weight'], 
                                        stride=1)
            
            o_low = F.batch_norm(
                o_low,
                self.weights[f'decoder.{task}.low_level_reduce.op.1.running_mean'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.running_var'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.weight']+
                f*weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.bias']+
                f*weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
                training=False
            )
            o_low = F.relu6(o_low)
            o = torch.cat((o_low, o), dim=1)

            # conv 1
            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_1.0.op.0.weight'], stride=1, 
                                    padding=1, groups=128+projected_filters)
            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_1.0.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_1.0.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_1.0.op.1.weight']+
                f*weights[f'decoder.{task}.conv_1.0.op.1.weight'],
                self.weights[f'decoder.{task}.conv_1.0.op.1.bias']+
                f*weights[f'decoder.{task}.conv_1.0.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_1.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_1.1.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.weight']+
                f*weights[f'decoder.{task}.conv_1.1.op.1.weight'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.bias']+
                f*weights[f'decoder.{task}.conv_1.1.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            # conv 2
            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_2.0.op.0.weight'], stride=1, 
                                    padding=1, groups=128)

            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_2.0.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_2.0.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_2.0.op.1.weight']+
                f*weights[f'decoder.{task}.conv_2.0.op.1.weight'],
                self.weights[f'decoder.{task}.conv_2.0.op.1.bias']+
                f*weights[f'decoder.{task}.conv_2.0.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_2.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_2.1.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.weight']+
                f*weights[f'decoder.{task}.conv_2.1.op.1.weight'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.bias']+
                f*weights[f'decoder.{task}.conv_2.1.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            # logits
            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_logits.weight'], 
                            self.weights[f'decoder.{task}.conv_logits.bias'])

            o = F.interpolate(o, size=input_shape, mode='bilinear', align_corners=False)
            out[task] = o
            
        return out
    
class NYU_ResNet34_Shared(nn.Module):
    
    def __init__(self, tasks):
        super().__init__()
        self.tasks = tasks
        self.TASK_CHANNEL_MAPPING = {
            'semseg': 41,
            'normals': 3,
            'depth': 1
        }
        self.MODEL_URL = 'https://download.pytorch.org/models/resnet34-333f7ec4.pth'
        self._norm_layer = nn.BatchNorm2d
        self.inplanes = 64
        self.dilation = 1
        replace_stride_with_dilation = [False, False, False]
        self.groups = 1
        self.base_width = 64
        layers = [3, 4, 6, 3]
        
        # stem
        self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = self._norm_layer(self.inplanes)        
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # backbone        
        blocks = []
        blocks.extend(self._make_layer(BasicBlock, 64, layers[0]))
        blocks.extend(self._make_layer(BasicBlock, 128, layers[1], stride=2,
                                       dilate=replace_stride_with_dilation[0]))
        blocks.extend(self._make_layer(BasicBlock, 256, layers[2], stride=2,
                                       dilate=replace_stride_with_dilation[1]))
        blocks.extend(self._make_layer(BasicBlock, 512, layers[3], stride=2,
                                       dilate=replace_stride_with_dilation[2]))   
        blocks.append(RASPP(512, 128))
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        self.encoder = nn.ModuleList(bl for bl in blocks)
        
        # decoder
        self.decoder = nn.ModuleDict({
            task: DeepLabV3PlusDecoder(
                in_channels_low=64,
                out_f_classifier=128,
                use_separable=True,
                activation='relu',
                num_outputs=self.TASK_CHANNEL_MAPPING[task])
            for task in self.tasks})    
        
        self._initialize_weights()
        self._load_imagenet_weights()
        
    def _make_layer(self, block, planes, blocks, stride=1, dilate=False):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation
        if dilate:
            self.dilation *= stride
            stride = 1
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, self.groups,
                            self.base_width, previous_dilation, norm_layer))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, groups=self.groups,
                                base_width=self.base_width, dilation=self.dilation,
                                norm_layer=norm_layer))

        return layers
    
    def _initialize_weights(self):
        # weight initialization
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d):
                if 'logits' in name:
                    # initialize final prediction layer with fixed std
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                else:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                if m.affine:
                    nn.init.ones_(m.weight)
                    nn.init.zeros_(m.bias)
    def _load_imagenet_weights(self):
        # we are using pretrained weights from torchvision.models:
        source_state_dict = torch.hub.load_state_dict_from_url(
            self.MODEL_URL, progress=False)
        target_state_dict = self.state_dict()
        
        mapped_state_dict = {}
        mapping = {'0':'1.0', '1':'1.1', '2':'1.2',
                   '3':'2.0', '4':'2.1', '5':'2.2', '6':'2.3',
                   '7':'3.0', '8':'3.1', '9':'3.2', '10':'3.3', '11':'3.4', '12':'3.5',
                   '13':'4.0', '14':'4.1', '15':'4.2'}
        for name_trg in target_state_dict:
            if name_trg.startswith('decoder') or name_trg.startswith('encoder.16'):
                continue  # can't load decoder and ASPP
            if name_trg.startswith('conv1'):
                name_src = name_trg
            elif name_trg.startswith('bn1'):
                name_src = name_trg
                parsed = name_src.split('.')
                if parsed[-1] == 'num_batches_tracked':
                    continue
            # this is highly specific to the current naming
            elif name_trg.startswith('encoder'):
                parsed = name_trg.split('.')
                layer_nr = parsed[1]
                op_1 = parsed[2]
                op_mid = ''
                if op_1 == 'downsample':
                    op_mid =  parsed[3]+'.'
                op_2 = parsed[-1]
                if op_2 == 'num_batches_tracked':
                    continue
                name_src = 'layer'+mapping[layer_nr]+'.'+op_1+'.'+op_mid+op_2
            else:
                raise ValueError
            mapped_state_dict[name_trg] = source_state_dict[name_src]
        self.load_state_dict(mapped_state_dict, strict=False)

    def forward(self, x):  
        input_shape = x.shape[-2:]
        
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
              
        for idx, l in enumerate(self.encoder):
            x = l(x)
            if idx == 2:
                x_interm = x.clone()
        
        out = {}
        for task in self.tasks:
            out[task] = self.decoder[task](x, x_interm, input_shape)
        
        return out