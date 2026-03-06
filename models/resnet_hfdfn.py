import torchvision
import torch
from torch import nn
from spcl.models.dsbn import DSBN2d, DSBN1d
from .equation import Equation_RK2,Equation_RK3,Equation_RK2_parallel,Equation_RK3_parallel,Equation_RK3_atten
from collections import OrderedDict
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.fft as fft

class HFDFN(nn.Module):
    def __init__(self, in_channels1=256, in_channels3=1024, out_channels=1024, d=64):
        super(HFDFN, self).__init__()
        self.d = d 
        self.channel_expand = nn.Conv2d(in_channels1, out_channels, kernel_size=1)
        self.proj1_low = nn.Linear(out_channels, d)
        self.proj3_low = nn.Linear(out_channels, d)
        self.proj1_high = nn.Linear(out_channels, d)
        self.proj3_high = nn.Linear(out_channels, d)
        self.sigma_low = 2.0
        self.sigma_high = 0.5

    def gaussian_filter(self, x, sigma):
        """高斯滤波"""
        kernel_size = int(6 * sigma + 1)
        kernel_1d = self._gaussian_kernel(kernel_size, sigma).to(x.device)
        kernel_2d = torch.outer(kernel_1d, kernel_1d) 
        kernel_2d = kernel_2d / kernel_2d.sum() 
        kernel = kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(x.size(1), 1, 1, 1)
        return F.conv2d(x, kernel, padding=kernel_size // 2, groups=x.size(1))

    def _gaussian_kernel(self, kernel_size, sigma):
        """生成高斯核"""
        x = torch.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1, dtype=torch.float32)
        g = torch.exp(-(x ** 2) / (2 * sigma ** 2))  
        g = g / g.sum()  
        return g
        
    def forward(self, layer1, layer3):
        layer1 = layer1.float()
        layer3 = layer3.float()
        layer1_expanded = self.channel_expand(layer1) 
        layer1_expanded = F.interpolate(layer1_expanded, size=layer3.shape[2:], mode='bilinear', align_corners=False)
        layer1_fft = fft.fft2(layer1_expanded)  # [1, 1024, H3, W3]
        layer3_fft = fft.fft2(layer3)  # [1, 1024, H3, W3]
        layer1_low = self.gaussian_filter(layer1_fft.real, self.sigma_low) + 1j * self.gaussian_filter(layer1_fft.imag, self.sigma_low)  
        layer1_high = layer1_fft - layer1_low  
        layer3_low = self.gaussian_filter(layer3_fft.real, self.sigma_low) + 1j * self.gaussian_filter(layer3_fft.imag, self.sigma_low) 
        layer3_high = layer3_fft - layer3_low  
        layer1_low = fft.ifft2(layer1_low).real  
        layer1_high = fft.ifft2(layer1_high).real 
        layer3_low = fft.ifft2(layer3_low).real
        layer3_high = fft.ifft2(layer3_high).real 
        B, C, H, W = layer1_low.shape
        Q_low = self.proj1_low(layer1_low.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, self.d).permute(0, 3, 1, 2)  # [B, d, H, W]
        K_low = self.proj3_low(layer3_low.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, self.d).permute(0, 3, 1, 2)  # [B, d, H, W]
        M_low = torch.softmax((Q_low * K_low).sum(dim=1, keepdim=True) / torch.sqrt(torch.tensor(self.d, dtype=torch.float32)), dim=1)  # [B, 1, H, W]
        Q_high = self.proj1_high(layer1_high.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, self.d).permute(0, 3, 1, 2)  # [B, d, H, W]
        K_high = self.proj3_high(layer3_high.permute(0, 2, 3, 1).reshape(B * H * W, C)).reshape(B, H, W, self.d).permute(0, 3, 1, 2)  # [B, d, H, W]
        M_high = torch.softmax((Q_high * K_high).sum(dim=1, keepdim=True) / torch.sqrt(torch.tensor(self.d, dtype=torch.float32)), dim=1)  # [B, 1, H, W]
        F_low = (1 - M_low) * layer3_low + M_low * layer1_low 
        F_high = (1 - M_high) * layer1_high + M_high * layer3_high  
        F_enh = self.cross_attention(F_low, F_high)  
        return F_enh

        
 def cross_attention(self, F_low, F_high):
        """Cross-attention fusion between low-frequency and high-frequency features"""
        B, C, H, W = F_low.shape
        F_low = F_low.permute(0, 2, 3, 1).reshape(B * H * W, C)  # [B*H*W, C]
        F_high = F_high.permute(0, 2, 3, 1).reshape(B * H * W, C)  # [B*H*W, C]
        
        # Query and Key projections
        Q = self.proj1_high(F_low)  # [B*H*W, d]
        K = self.proj3_high(F_high)  # [B*H*W, d]
        V = F_high  # [B*H*W, C]
        
        # Attention scores
        attention_scores = torch.matmul(Q, K.T) / torch.sqrt(torch.tensor(self.d, dtype=torch.float32))  # [B*H*W, B*H*W]
        attention_weights = torch.softmax(attention_scores, dim=-1)  # [B*H*W, B*H*W]
        
        # Weighted sum
        F_enh = torch.matmul(attention_weights, V).reshape(B, H, W, C).permute(0, 3, 1, 2)  # [B, C, H, W]
        return F_enh

class Backbone(nn.Sequential):
    """ResNet骨干网络"""
    def __init__(self, resnet):
        super(Backbone, self).__init__()
        self.feature1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.layer1 = nn.Sequential(resnet.layer1)
        self.layer2 = nn.Sequential(resnet.layer2)
        self.layer3 = nn.Sequential(resnet.layer3)
        self.hfdfn = HFDFN()
        self.out_channels = 1024

    def forward(self, x):
        feat = self.feature1(x)
        layer1 = self.layer1(feat)
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        target_dtype = layer3.dtype
        enhanced_feat = self.hfdfn(layer1, layer3)
        if target_dtype == torch.float16:
            enhanced_feat = enhanced_feat.half()
        elif target_dtype == torch.float32:
            pass  
        else:
            raise ValueError(f"Unsupported dtype: {target_dtype}")
        return OrderedDict([["feat_res4", layer3]])

class Res5Head(nn.Sequential):
    def __init__(self, resnet):
        super(Res5Head, self).__init__(OrderedDict([["layer4", resnet.layer4]]))  # res5
        self.out_channels = [1024, 2048]

    def forward(self, x):
        feat = super(Res5Head, self).forward(x)
        x = F.adaptive_max_pool2d(x, 1)
        feat = F.adaptive_max_pool2d(feat, 1)
        return OrderedDict([["feat_res4", x], ["feat_res5", feat]])
    
    def bottleneck_forward(self, bottleneck, x, is_source):
        identity = x

        out = bottleneck.conv1(x)
        out = bottleneck.bn1(out, is_source)
        out = bottleneck.relu(out)
        out = bottleneck.conv2(out)
        out = bottleneck.bn2(out, is_source)
        out = bottleneck.relu(out)
        out = bottleneck.conv3(out)
        out = bottleneck.bn3(out, is_source)
        if bottleneck.downsample is not None:
            for module in bottleneck.downsample:
                if not isinstance(module, DSBN2d):
                    identity = module(x)
                else:
                    identity = module(identity, is_source)
        out += identity
        out = bottleneck.relu(out)
        return out

    def forward(self, x, is_source=True):
        #对于reid head的dsbn特殊处理
        #需要取出没有child的module组成list一次执行，可以避免递归中重新实现所有带is_source的forward
        #Bottleneck的forward步骤有缺失
        module_seq=[]
        is_reid_head = False
        for _, (child_name, child) in enumerate(self.named_modules()):
            if isinstance(child, DSBN2d) or isinstance(child, DSBN1d):
                is_reid_head = True
            if isinstance(child, torchvision.models.resnet.Bottleneck):
                module_seq.append(child)
        if is_reid_head:
            feat = x.clone()
            for module in module_seq:
                feat = self.bottleneck_forward(module, feat, is_source)
        else:
            feat = super(Res5Head, self).forward(x)
        x = F.adaptive_max_pool2d(x, 1)
        feat = F.adaptive_max_pool2d(feat, 1)
        return OrderedDict([["feat_res4", x], ["feat_res5", feat]])


def build_resnet(name="resnet50", pretrained=True):
    resnet = torchvision.models.resnet.__dict__[name](pretrained=pretrained)

    # freeze layers
    resnet.conv1.weight.requires_grad_(False)
    resnet.bn1.weight.requires_grad_(False)
    resnet.bn1.bias.requires_grad_(False)

    return Backbone(resnet), Res5Head(resnet)

class SimAM(torch.nn.Module):
    def __init__(self, channels = None, e_lambda = 1e-4):
        super(SimAM, self).__init__()

        self.activaton = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):

        b, c, h, w = x.size()
        
        n = w * h - 1

        x_minus_mu_square = (x - x.mean(dim=[2,3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2,3], keepdim=True) / n + self.e_lambda)) + 0.5

        return x * self.activaton(y)
    
class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)

class ChannelGate(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=['avg', 'max']):
        super(ChannelGate, self).__init__()
        self.gate_channels = gate_channels
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels, gate_channels // reduction_ratio),
            nn.ReLU(),
            nn.Linear(gate_channels // reduction_ratio, gate_channels)
            )
        self.pool_types = pool_types
    def forward(self, x):
        channel_att_sum = None
        for pool_type in self.pool_types:
            if pool_type=='avg':
                avg_pool = F.avg_pool2d( x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
                channel_att_raw = self.mlp( avg_pool )
            elif pool_type=='max':
                max_pool = F.max_pool2d( x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
                channel_att_raw = self.mlp( max_pool )
            elif pool_type=='lp':
                lp_pool = F.lp_pool2d( x, 2, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
                channel_att_raw = self.mlp( lp_pool )
            elif pool_type=='lse':
                # LSE pool only
                lse_pool = logsumexp_2d(x)
                channel_att_raw = self.mlp( lse_pool )

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = F.sigmoid( channel_att_sum ).unsqueeze(2).unsqueeze(3).expand_as(x)
        return x * scale

def logsumexp_2d(tensor):
    tensor_flatten = tensor.view(tensor.size(0), tensor.size(1), -1)
    s, _ = torch.max(tensor_flatten, dim=2, keepdim=True)
    outputs = s + (tensor_flatten - s).exp().sum(dim=2, keepdim=True).log()
    return outputs

class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1 )

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)
    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = F.sigmoid(x_out) # broadcasting
        return x * scale


class MLP(nn.Module):
    def __init__(self, num_features, expansion_factor, dropout):
        super().__init__()
        num_hidden = num_features * expansion_factor
        self.fc1 = nn.Linear(num_features, num_hidden)
        self.dropout1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(num_hidden, num_features)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        x = self.dropout1(F.gelu(self.fc1(x)))
        x = self.dropout2(self.fc2(x))
        return x


class TokenMixer(nn.Module):
    def __init__(self, num_features, image_size ,num_patches, expansion_factor, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)
        self.mlp = MLP(num_patches, expansion_factor, dropout)
        self.image_size = image_size        
        self.spatial_att = SpatialGate()

    def SpatialGate_forward(self, x):
        residual =x 
        BB, HH_WW, CC = x.shape
        HH =  WW = int(math.sqrt(HH_WW))
        x = x.reshape(BB, CC, HH, WW)
        x = self.spatial_att(x)
        x = x.permute(0, 2, 3, 1)
        x = x.view(BB, -1, CC)
        x = residual + x    
        return x

    def forward(self, x):
        # x.shape == (batch_size, num_patches, num_features)
        residual = x
        x_pre_norm = self.SpatialGate_forward((x))
        x = self.norm(x_pre_norm)
        x = x.transpose(1, 2)
        # x.shape == (batch_size, num_features, num_patches)
        x = self.mlp(x)
        x = x.transpose(1, 2)
        # x.shape == (batch_size, num_patches, num_features)
        out = x + residual
        return out


class ChannelMixer(nn.Module):
    def __init__(self, num_features, image_size, num_patches, expansion_factor, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)
        self.mlp = MLP(num_features, expansion_factor, dropout)
        self.image_size =image_size
        self.channel_att = ChannelGate(num_features, )

    def ChannelGate_forward(self, x):
        residual =x 
        BB, HH_WW, CC = x.shape
        HH =  WW = int(math.sqrt(HH_WW))       
        x = x.reshape(BB, CC, HH, WW)
        x = self.channel_att(x)
        x = x.permute(0, 2, 3, 1)
        x = x.view(BB, -1, CC)
        x = residual + x    
        return x

    def forward(self, x):
        # x.shape == (batch_size, num_patches, num_features)
        residual = x
        x_pre_norm = self.ChannelGate_forward(x)
        x = self.norm(x_pre_norm)
        x = self.mlp(x)
        # x.shape == (batch_size, num_patches, num_features)
        out = x + residual
        return out


class MixerLayer(nn.Module):
    def __init__(self, num_features, image_size, num_patches, expansion_factor, dropout):
        super().__init__()
        self.token_mixer = TokenMixer(
            num_patches, image_size, num_features, expansion_factor, dropout
        )
        self.channel_mixer = ChannelMixer(
            num_patches, image_size, num_features, expansion_factor, dropout
        )

    def forward(self, x):
        # x.shape == (batch_size, num_patches, num_features)
        x = self.token_mixer(x)
        x = self.channel_mixer(x)
        # x.shape == (batch_size, num_patches, num_features)
        return x


def check_sizes(image_size, patch_size):
    sqrt_num_patches, remainder = divmod(image_size, patch_size)
    assert remainder == 0, "`image_size` must be divisibe by `patch_size`"
    num_patches = sqrt_num_patches ** 2
    return num_patches


class ARM_Mixer(nn.Module):
    def __init__(
        self,
        image_size=14,
        patch_size=1,
        in_channels=256,
        num_features=256,
        expansion_factor=3,        
        dropout=0.5,
    ):
        num_patches = check_sizes(image_size, patch_size)
        super().__init__()
        
        self.mixers = MixerLayer(num_patches, image_size, num_features, expansion_factor, dropout)
        self.simam = SimAM()

    def forward(self, x):
        residual = x
        BB, CC, HH, WW= x.shape
        patches = x.permute(0, 2, 3, 1)
        patches = patches.view(BB, -1, CC)
        # patches.shape == (batch_size, num_patches, num_features)
        embedding = self.mixers(patches)
        
        embedding_rearrange = embedding.reshape(BB, CC,HH,WW)
        embedding_final = embedding_rearrange + self.simam(x)+x
        return embedding_final
    
class TripletAttention(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=16, pool_types=['avg', 'max'], no_spatial=False):
        super(TripletAttention, self).__init__()
        self.ChannelGateH = SpatialGate()
        self.ChannelGateW = SpatialGate()
        self.no_spatial=no_spatial
        if not no_spatial:
            self.SpatialGate = SpatialGate()
    def forward(self, x):
        x_perm1 = x.permute(0,2,1,3).contiguous()
        x_out1 = self.ChannelGateH(x_perm1)
        x_out11 = x_out1.permute(0,2,1,3).contiguous()
        x_perm2 = x.permute(0,3,2,1).contiguous()
        x_out2 = self.ChannelGateW(x_perm2)
        x_out21 = x_out2.permute(0,3,2,1).contiguous()
        if not self.no_spatial: 
            x_out = self.SpatialGate(x)
            x_out = (1/3)*(x_out + x_out11 + x_out21)
        else:
            x_out = (1/2)*(x_out11 + x_out21)
        
        return x_out    