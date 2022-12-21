import copy
import torch
import torch.nn as nn 
import torch.nn.functional as F


def activation_func(activation):
    return nn.ModuleDict({
        'relu': nn.ReLU(inplace=True),
        'relu6': nn.ReLU6(inplace=True),
        'none': nn.Identity()
    })[activation]

class ConvBNReLU(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, affine=True, activation='relu'):
        super().__init__()
        self.op = nn.Sequential(
            nn.Conv2d(in_channels,
                      out_channels,
                      kernel_size,
                      stride=stride,
                      padding=padding,
                      dilation=dilation,
                      groups=groups,
                      bias=False),
            nn.BatchNorm2d(out_channels, affine=affine),
            activation_func(activation)
        )

    def forward(self, x):
        return self.op(x)
        
class RASPP(nn.Module):

    def __init__(self, in_channels, out_channels, activation='relu6',
                 drop_rate=0, final_affine=True):
        super().__init__()

        self.drop_rate = drop_rate

        # 1x1 convolution
        self.aspp_branch_1 = ConvBNReLU(in_channels,
                                        out_channels,
                                        kernel_size=1,
                                        stride=1,
                                        activation=activation)
        # image pooling feature
        self.aspp_branch_2 = nn.Sequential(
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            ConvBNReLU(in_channels, out_channels, kernel_size=1, stride=1,
                       activation=activation))

        self.aspp_projection = ConvBNReLU(2 * out_channels, out_channels, kernel_size=1, stride=1,
                                          activation=activation, affine=final_affine)

    def forward(self, x):
        h, w = x.size(2), x.size(3)

        branch_1 = self.aspp_branch_1(x)
        branch_2 = self.aspp_branch_2(x)
        branch_2 = nn.functional.interpolate(input=branch_2, size=(h, w),
                                             mode='bilinear', align_corners=False)

        # Concatenate the parallel streams
        out = torch.cat([branch_1, branch_2], dim=1)

        if self.drop_rate > 0:
            out = nn.functional.dropout(
                out, p=self.drop_rate, training=self.training)
        out = self.aspp_projection(out)

        return out

class InvertedResidual(nn.Module):

    def __init__(self, in_channels, out_channels, stride, expansion, kernel_size=3, groups=1,
                 dilation=1, skip_connect=True, final_affine=True, activation='relu'):
        super().__init__()
        assert kernel_size in [1, 3, 5, 7]
        assert stride in [1, 2]
        if stride == 2 and dilation > 1:
            stride = 1
            dilation = dilation // 2
        padding = int((kernel_size - 1) * dilation / 2)
        hidden_dim = round(in_channels * expansion)

        self.chain = []
        if expansion != 1:
            self.chain.append(ConvBNReLU(in_channels,
                                         hidden_dim,
                                         1,
                                         stride=1,
                                         padding=0,
                                         groups=groups,
                                         activation=activation))
        self.chain.extend([
            ConvBNReLU(hidden_dim,
                       hidden_dim,
                       kernel_size,
                       stride=stride,
                       padding=padding,
                       groups=hidden_dim,
                       dilation=dilation,
                       activation=activation),
            ConvBNReLU(hidden_dim,
                       out_channels,
                       1,
                       stride=1,
                       padding=0,
                       groups=groups,
                       affine=final_affine,
                       activation='none')])
        self.chain = nn.Sequential(*self.chain)

        if skip_connect and in_channels == out_channels and stride == 1:
            self.res_flag = True
        else:
            self.res_flag = False

    def forward(self, x):
        identity = x
        out = self.chain(x)
        if self.res_flag:
            out += identity
        return out

class DeepLabV3PlusDecoder(nn.Module):

    def __init__(self,
                 num_outputs,
                 in_channels_low=256,
                 out_f_classifier=256,
                 use_separable=False,
                 activation='relu'):

        super().__init__()

        projected_filters = 48

        self.low_level_reduce = ConvBNReLU(in_channels_low,
                                           projected_filters,
                                           kernel_size=1,
                                           stride=1,
                                           activation=activation)

        if use_separable:
            self.conv_1 = nn.Sequential(ConvBNReLU(out_f_classifier + projected_filters,
                                                   out_f_classifier + projected_filters,
                                                   kernel_size=3,
                                                   stride=1,
                                                   padding=1,
                                                   groups=out_f_classifier + projected_filters,
                                                   activation=activation),
                                        ConvBNReLU(out_f_classifier + projected_filters,
                                                   out_f_classifier,
                                                   kernel_size=1,
                                                   stride=1,
                                                   activation=activation))
            self.conv_2 = nn.Sequential(ConvBNReLU(out_f_classifier,
                                                   out_f_classifier,
                                                   kernel_size=3,
                                                   stride=1,
                                                   padding=1,
                                                   groups=out_f_classifier,
                                                   activation=activation),
                                        ConvBNReLU(out_f_classifier,
                                                   out_f_classifier,
                                                   kernel_size=1,
                                                   stride=1,
                                                   activation=activation))
        else:
            self.conv_1 = ConvBNReLU(out_f_classifier + projected_filters,
                                     out_f_classifier,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1,
                                     activation=activation)
            self.conv_2 = ConvBNReLU(out_f_classifier,
                                     out_f_classifier,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1,
                                     activation=activation)

        self.conv_logits = nn.Conv2d(out_f_classifier,
                                     num_outputs,
                                     kernel_size=1,
                                     bias=True)

    def forward(self, x, x_low, input_shape):
        decoder_height, decoder_width = x_low.shape[-2:]
        x = nn.functional.interpolate(x,
                                      size=(decoder_height, decoder_width),
                                      mode='bilinear',
                                      align_corners=False)
        x_low = self.low_level_reduce(x_low)
        x = torch.cat((x_low, x), dim=1)
        x = self.conv_1(x)
        x = self.conv_2(x)
        x = self.conv_logits(x)
        x = nn.functional.interpolate(x,
                                      size=input_shape,
                                      mode='bilinear',
                                      align_corners=False)
        return x

class SupernetLayer(nn.Module):
    
    def __init__(self, block, num_tasks):
        super().__init__()
        self.n = num_tasks
        self.blocks = nn.ModuleList([copy.deepcopy(block) for _ in range(self.n)])
        init_logits = torch.ones((self.n,self.n))
        init_logits /= init_logits.sum(dim=1, keepdim=True) 
        self.D = nn.Parameter(init_logits)
    
    def make_out(self, x, D_sampled, idx):
        d = D_sampled[idx,:]
        out = d[0]*x[0]
        for i in range(1,len(x)):
            out += d[i]*x[i]
        return out
    
    def forward(self, x, logits=None, tau=1., hard=True):
        if logits is not None:
            weights = logits
        else:
            weights = F.gumbel_softmax(self.D, tau=tau, hard=hard)
        out = [self.make_out(x,weights,i) for i in range(self.n)]
        out = [l(x) for l,x in zip(self.blocks, out)]
        return out 
    

class SuperMobileNetV2(nn.Module):

    def __init__(self, tasks):

        super().__init__()
        self.tasks = tasks
        self.n = len(tasks)

        # First conv
        self.stem = ConvBNReLU(in_channels=3,
                                       out_channels=32,
                                       kernel_size=3,
                                       stride=2,
                                       padding=1,
                                       activation='relu6')
        blocks = [
            InvertedResidual(
                32, 16, 1, 1, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                16, 24, 2, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                24, 24, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                24, 32, 2, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                32, 32, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                32, 32, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                32, 64, 2, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                64, 64, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                64, 64, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                64, 64, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                64, 96, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                96, 96, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                96, 96, 1, 6, dilation=1, activation='relu6', final_affine=False),
            InvertedResidual(
                96, 160, 2, 6, dilation=2, activation='relu6', final_affine=False),
            InvertedResidual(
                160, 160, 1, 6, dilation=2, activation='relu6', final_affine=False),
            InvertedResidual(
                160, 160, 1, 6, dilation=2, activation='relu6', final_affine=False),
            InvertedResidual(
                160, 320, 1, 6, dilation=2, activation='relu6', final_affine=False),
            RASPP(320, 128, activation='relu6', drop_rate=0.1)
        ]
        self.encoder = nn.ModuleList(SupernetLayer(
            bl, self.n) for bl in blocks)
        
    def _forward_sampled(self, x, tau=1., hard=True):        
        x = self.stem(x)        
        x = [x for _ in range(self.n)]
        
        for idx, l in enumerate(self.encoder):
            x = l(x, tau=tau, hard=hard)
            if idx == 2:
                x_interm = [t_feat.clone() for t_feat in x]
            
        return x, x_interm
    
    def _forward_fixed(self, x, W):        
        x = self.stem(x)
        x = [x for _ in range(self.n)]
        
        for idx in range(len(self.encoder)):
            x = self.encoder[idx](x, logits=W[idx])
            if idx == 2:
                x_interm = [t_feat.clone() for t_feat in x]
            
        return x, x_interm      

    def forward(self, x, W=None, tau=1., hard=True):
        if W is not None:
            return self._forward_fixed(x, W)
        return self._forward_sampled(x, tau=tau, hard=hard)