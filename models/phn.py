import torch
import torch.nn as nn
import torch.nn.functional as F 
from models.nets import NYU_ResNet34

class PHN(nn.Module):
    def __init__(
            self, preference_dim=3, preference_embedding_dim=32, hidden_dim=100,
            num_chunks=105, chunk_embedding_dim=64, num_ws=21, w_dim=10000, bn=False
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
        self.bn = bn
        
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
        from models.config_phn import get_config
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
            if self.bn and len(shapes) > 1:
                continue
            else:
                out_dict[name] = weight_vector[position:position+shapes.numel()].reshape(shapes)
                position += shapes.numel()
        return out_dict
    

class TargetNetPHN(nn.Module):

    def __init__(self, 
        tasks = ['semseg', 'normals', 'depth']
    ):
        super().__init__()
        self.tasks = tasks 
        self.num_tasks = len(tasks)
        
    def forward(self, x, weights):
        input_shape = x.shape[-2:]

        x = self.forward_init(x, weights)
        
        x = self.forward_block(x, weights, 0)
        x = self.forward_block(x, weights, 1)  
        x = self.forward_block(x, weights, 2)  
        x_interm = x.clone() 
        x = self.forward_block(x, weights, 3)  
        x = self.forward_block(x, weights, 4)  
        x = self.forward_block(x, weights, 5)  
        x = self.forward_block(x, weights, 6)  
        x = self.forward_block(x, weights, 7)  
        x = self.forward_block(x, weights, 8)  
        x = self.forward_block(x, weights, 9)  
        x = self.forward_block(x, weights, 10)  
        x = self.forward_block(x, weights, 11)     
        x = self.forward_block(x, weights, 12)
        x = self.forward_block(x, weights, 13)
        x = self.forward_block(x, weights, 14)
        x = self.forward_block(x, weights, 15)
        
        x = self.forward_raspp(x, weights)

        x = self.forward_decoder(x, x_interm, weights, input_shape)

        return x
        
    def forward_init(self, x, weights):
        """Before blocks
        """
        device = x.device
        x = F.conv2d(x, weights['encoder.conv1.weight'], stride=2, padding=3)
        x = F.batch_norm(
            x,
            torch.zeros(x.data.size()[1]).to(device),
            torch.ones(x.data.size()[1]).to(device),
            weights['encoder.bn1.weight'],
            weights['encoder.bn1.bias'],
            training=True
        )
        x = F.relu(x)
        x = F.max_pool2d(x, kernel_size=3, stride=2, padding=1, dilation=1)

        return x

    def forward_block(self, x, weights, layer):    
        device = x.device
                
        if layer==3 or layer==7 or layer==13:
            o = F.conv2d(x, weights[f'encoder.encoder.{layer}.conv1.weight'], stride=2, padding=1)
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'encoder.encoder.{layer}.bn1.weight'],
                weights[f'encoder.encoder.{layer}.bn1.bias'],
                training=True
            )
            o = F.relu(o)

            o = F.conv2d(o, weights[f'encoder.encoder.{layer}.conv2.weight'], padding=1)
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'encoder.encoder.{layer}.bn2.weight'],
                weights[f'encoder.encoder.{layer}.bn2.bias'],
                training=True
            )

            o_d = F.conv2d(x, weights[f'encoder.encoder.{layer}.downsample.0.weight'], stride=2)
            o_d = F.batch_norm(
                o_d,
                torch.zeros(o_d.data.size()[1]).to(device),
                torch.ones(o_d.data.size()[1]).to(device),
                weights[f'encoder.encoder.{layer}.downsample.1.weight'],
                weights[f'encoder.encoder.{layer}.downsample.1.bias'],
                training=True
            )

            o += o_d
            out = F.relu(o)        
        else:
            o = F.conv2d(x, weights[f'encoder.encoder.{layer}.conv1.weight'], padding=1)
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'encoder.encoder.{layer}.bn1.weight'],
                weights[f'encoder.encoder.{layer}.bn1.bias'],
                training=True
            )
            o = F.relu(o)

            o = F.conv2d(o, weights[f'encoder.encoder.{layer}.conv2.weight'], padding=1)
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'encoder.encoder.{layer}.bn2.weight'],
                weights[f'encoder.encoder.{layer}.bn2.bias'],
                training=True
            )

            o += x
            out = F.relu(o)
            
        return out
    
    def forward_raspp(self, x, weights):
        device = x.device
        h, w = x.size(2), x.size(3)
        
        
        # Branch 1
        o1 = F.conv2d(x, weights[f'encoder.encoder.16.aspp_branch_1.op.0.weight'], stride=1)

        o1 = F.batch_norm(
            o1,
            torch.zeros(o1.data.size()[1]).to(device),
            torch.ones(o1.data.size()[1]).to(device),
            weights[f'encoder.encoder.16.aspp_branch_1.op.1.weight'],
            weights[f'encoder.encoder.16.aspp_branch_1.op.1.bias'],
            training=True
        )
        o1 = F.relu6(o1)

        # Branch 2
        o2 = F.adaptive_avg_pool2d(x, output_size=(1,1))
        o2 = F.conv2d(o2, weights[f'encoder.encoder.16.aspp_branch_2.1.op.0.weight'], stride=1)

        o2 = F.batch_norm(
            o2,
            torch.zeros(o2.data.size()[1]).to(device),
            torch.ones(o2.data.size()[1]).to(device),
            weights[f'encoder.encoder.16.aspp_branch_2.1.op.1.weight'],
            weights[f'encoder.encoder.16.aspp_branch_2.1.op.1.bias'],
            training=True
        )
        o2 = F.relu6(o2)
        o2 = F.interpolate(input=o2, size=(h, w), mode='bilinear', align_corners=False)

        # Projection branch
        o = torch.cat([o1, o2], dim=1)

        o = F.conv2d(o, weights[f'encoder.encoder.16.aspp_projection.op.0.weight'], stride=1)

        o = F.batch_norm(
            o,
            torch.zeros(o.data.size()[1]).to(device),
            torch.ones(o.data.size()[1]).to(device),
            weights[f'encoder.encoder.16.aspp_projection.op.1.weight'],
            weights[f'encoder.encoder.16.aspp_projection.op.1.bias'],
            training=True
        )
        out = F.relu6(o)

        return out 

    def forward_decoder(self, x, x_interm, weights, input_shape):
        device = x[0].device
        
        projected_filters = 48
        
        out = {task:None for task in self.tasks}
        for i,task in enumerate(self.tasks):
            decoder_height, decoder_width = x_interm.shape[-2:]
            o = F.interpolate(x, size=(decoder_height, decoder_width), mode='bilinear', align_corners=False)
            # low-level reduce
            o_low = F.conv2d(x_interm, weights[f'decoder.{task}.low_level_reduce.op.0.weight'], stride=1)
            
            o_low = F.batch_norm(
                o_low,
                torch.zeros(o_low.data.size()[1]).to(device),
                torch.ones(o_low.data.size()[1]).to(device),
                weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
                weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
                training=True
            )
            o_low = F.relu6(o_low)
            o = torch.cat((o_low, o), dim=1)

            # conv 1
            o = F.conv2d(o, weights[f'decoder.{task}.conv_1.0.op.0.weight'], stride=1, 
                                    padding=1, groups=128+projected_filters)
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'decoder.{task}.conv_1.0.op.1.weight'],
                weights[f'decoder.{task}.conv_1.0.op.1.bias'],
                training=True
            )
            o = F.relu6(o)

            o = F.conv2d(o, weights[f'decoder.{task}.conv_1.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'decoder.{task}.conv_1.1.op.1.weight'],
                weights[f'decoder.{task}.conv_1.1.op.1.bias'],
                training=True
            )
            o = F.relu6(o)

            # conv 2
            o = F.conv2d(o, weights[f'decoder.{task}.conv_2.0.op.0.weight'], stride=1, 
                                    padding=1, groups=128)

            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'decoder.{task}.conv_2.0.op.1.weight'],
                weights[f'decoder.{task}.conv_2.0.op.1.bias'],
                training=True
            )
            o = F.relu6(o)

            o = F.conv2d(o, weights[f'decoder.{task}.conv_2.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                torch.zeros(o.data.size()[1]).to(device),
                torch.ones(o.data.size()[1]).to(device),
                weights[f'decoder.{task}.conv_2.1.op.1.weight'],
                weights[f'decoder.{task}.conv_2.1.op.1.bias'],
                training=True
            )
            o = F.relu6(o)

            # logits
            o = F.conv2d(o, weights[f'decoder.{task}.conv_logits.weight'], 
                            weights[f'decoder.{task}.conv_logits.bias'])

            o = F.interpolate(o, size=input_shape, mode='bilinear', align_corners=False)
            out[task] = o
            
        return out
    
# ---------------------------------------

class TargetNetPHN_BN(nn.Module):

    def __init__(self, 
        tasks = ['semseg', 'normals', 'depth'],
        path = '/net/acadia14a/data/draychaudhuri/exps/dynamic_nas/nyu/supernet_resnet34_shared/checkpoint_149.pth'
        
    ):
        super().__init__()
        self.tasks = tasks 
        self.num_tasks = len(tasks)
        state_dict = torch.load(path)
        state_dict = state_dict['state_dict']
        self.supernet = NYU_ResNet34()
        self.supernet.load_state_dict(state_dict)
        self.supernet.cuda()
        self.weights = self.supernet.state_dict()
        
    def forward(self, x, weights):
        input_shape = x.shape[-2:]

        x = self.forward_init(x, weights)
        
        x = self.forward_block(x, weights, 0)
        x = self.forward_block(x, weights, 1)  
        x = self.forward_block(x, weights, 2)  
        x_interm = x.clone() 
        x = self.forward_block(x, weights, 3)  
        x = self.forward_block(x, weights, 4)  
        x = self.forward_block(x, weights, 5)  
        x = self.forward_block(x, weights, 6)  
        x = self.forward_block(x, weights, 7)  
        x = self.forward_block(x, weights, 8)  
        x = self.forward_block(x, weights, 9)  
        x = self.forward_block(x, weights, 10)  
        x = self.forward_block(x, weights, 11)     
        x = self.forward_block(x, weights, 12)
        x = self.forward_block(x, weights, 13)
        x = self.forward_block(x, weights, 14)
        x = self.forward_block(x, weights, 15)
        
        x = self.forward_raspp(x, weights)

        x = self.forward_decoder(x, x_interm, weights, input_shape)

        return x
        
    def forward_init(self, x, weights):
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
    
    def forward_block(self, x, weights, layer):    
        device = x.device
                
        if layer==3 or layer==7 or layer==13:
            o = F.conv2d(x, self.weights[f'encoder.encoder.{layer}.blocks.0.conv1.weight'], stride=2, padding=1)
            o = F.batch_norm(
                o,
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.running_mean'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.running_var'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.weight'] + 
                weights[f'encoder.encoder.{layer}.bn1.weight'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.bias'] +
                weights[f'encoder.encoder.{layer}.bn1.bias'],
                training=False
            )            

            o = F.relu(o)

            o = F.conv2d(o, self.weights[f'encoder.encoder.{layer}.blocks.0.conv2.weight'], padding=1)
            o = F.batch_norm(
                o,
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.running_mean'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.running_var'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.weight'] + 
                weights[f'encoder.encoder.{layer}.bn2.weight'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.bias'] +
                weights[f'encoder.encoder.{layer}.bn2.bias'],
                training=False
            )

            o_d = F.conv2d(x, self.weights[f'encoder.encoder.{layer}.blocks.0.downsample.0.weight'], stride=2)
            o_d = F.batch_norm(
                o_d,
                self.weights[f'encoder.encoder.{layer}.blocks.0.downsample.1.running_mean'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.downsample.1.running_var'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.downsample.1.weight'] + 
                weights[f'encoder.encoder.{layer}.downsample.1.weight'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.downsample.1.bias'] +
                weights[f'encoder.encoder.{layer}.downsample.1.bias'],
                training=False
            )

            o += o_d
            out = F.relu(o)        
        else:
            o = F.conv2d(x, self.weights[f'encoder.encoder.{layer}.blocks.0.conv1.weight'], padding=1)
            o = F.batch_norm(
                o,
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.running_mean'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.running_var'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.weight'] + 
                weights[f'encoder.encoder.{layer}.bn1.weight'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn1.bias'] +
                weights[f'encoder.encoder.{layer}.bn1.bias'],
                training=False
            )
            o = F.relu(o)

            o = F.conv2d(o, self.weights[f'encoder.encoder.{layer}.blocks.0.conv2.weight'], padding=1)
            o = F.batch_norm(
                o,
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.running_mean'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.running_var'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.weight'] + 
                weights[f'encoder.encoder.{layer}.bn2.weight'],
                self.weights[f'encoder.encoder.{layer}.blocks.0.bn2.bias'] +
                weights[f'encoder.encoder.{layer}.bn2.bias'],
                training=False
            )

            o += x
            out = F.relu(o)
            
        return out
    
    def forward_raspp(self, x, weights):
        device = x.device
        h, w = x.size(2), x.size(3)        
        
        # Branch 1
        o1 = F.conv2d(x, self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_1.op.0.weight'], stride=1)

        o1 = F.batch_norm(
            o1,
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_1.op.1.running_mean'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_1.op.1.running_var'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_1.op.1.weight']+
            weights[f'encoder.encoder.16.aspp_branch_1.op.1.weight'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_1.op.1.bias']+
            weights[f'encoder.encoder.16.aspp_branch_1.op.1.bias'],
            training=False
        )
        o1 = F.relu6(o1)

        # Branch 2
        o2 = F.adaptive_avg_pool2d(x, output_size=(1,1))
        o2 = F.conv2d(o2, self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_2.1.op.0.weight'], stride=1)

        o2 = F.batch_norm(
            o2,
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_2.1.op.1.running_mean'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_2.1.op.1.running_var'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_2.1.op.1.weight']+
            weights[f'encoder.encoder.16.aspp_branch_2.1.op.1.weight'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_branch_2.1.op.1.bias']+
            weights[f'encoder.encoder.16.aspp_branch_2.1.op.1.bias'],
            training=False
        )
        o2 = F.relu6(o2)
        o2 = F.interpolate(input=o2, size=(h, w), mode='bilinear', align_corners=False)

        # Projection branch
        o = torch.cat([o1, o2], dim=1)

        o = F.conv2d(o, self.weights[f'encoder.encoder.16.blocks.0.aspp_projection.op.0.weight'], stride=1)

        o = F.batch_norm(
            o,
            self.weights[f'encoder.encoder.16.blocks.0.aspp_projection.op.1.running_mean'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_projection.op.1.running_var'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_projection.op.1.weight']+
            weights[f'encoder.encoder.16.aspp_projection.op.1.weight'],
            self.weights[f'encoder.encoder.16.blocks.0.aspp_projection.op.1.bias']+
            weights[f'encoder.encoder.16.aspp_projection.op.1.bias'],
            training=False
        )
        out = F.relu6(o)

        return out 

    def forward_decoder(self, x, x_interm, weights, input_shape):
        device = x.device
        
        projected_filters = 48
        
        out = {task:None for task in self.tasks}
        for i,task in enumerate(self.tasks):
            decoder_height, decoder_width = x_interm.shape[-2:]
            o = F.interpolate(x, size=(decoder_height, decoder_width), mode='bilinear', align_corners=False)
            # low-level reduce
            o_low = F.conv2d(x_interm, self.weights[f'decoder.{task}.low_level_reduce.op.0.weight'], 
                                        stride=1)
            
            o_low = F.batch_norm(
                o_low,
                self.weights[f'decoder.{task}.low_level_reduce.op.1.running_mean'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.running_var'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.weight']+
                weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
                self.weights[f'decoder.{task}.low_level_reduce.op.1.bias']+
                weights[f'decoder.{task}.low_level_reduce.op.1.weight'],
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
                weights[f'decoder.{task}.conv_1.0.op.1.weight'],
                self.weights[f'decoder.{task}.conv_1.0.op.1.bias']+
                weights[f'decoder.{task}.conv_1.0.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_1.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_1.1.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.weight']+
                weights[f'decoder.{task}.conv_1.1.op.1.weight'],
                self.weights[f'decoder.{task}.conv_1.1.op.1.bias']+
                weights[f'decoder.{task}.conv_1.1.op.1.bias'],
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
                weights[f'decoder.{task}.conv_2.0.op.1.weight'],
                self.weights[f'decoder.{task}.conv_2.0.op.1.bias']+
                weights[f'decoder.{task}.conv_2.0.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_2.1.op.0.weight'], stride=1)
            
            o = F.batch_norm(
                o,
                self.weights[f'decoder.{task}.conv_2.1.op.1.running_mean'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.running_var'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.weight']+
                weights[f'decoder.{task}.conv_2.1.op.1.weight'],
                self.weights[f'decoder.{task}.conv_2.1.op.1.bias']+
                weights[f'decoder.{task}.conv_2.1.op.1.bias'],
                training=False
            )
            o = F.relu6(o)

            # logits
            o = F.conv2d(o, self.weights[f'decoder.{task}.conv_logits.weight'], 
                            self.weights[f'decoder.{task}.conv_logits.bias'])

            o = F.interpolate(o, size=input_shape, mode='bilinear', align_corners=False)
            out[task] = o
            
        return out