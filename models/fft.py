import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.fft import fft2, ifft2

class FFTLayer(nn.Module):
    """频域分解层（BCHW输入）"""
    def __init__(self, ratio=(3,4,3)):
        super().__init__()
        self.ratio = ratio
        self.total = sum(ratio)
    
    def forward(self, x):
        B, C, H, W = x.size()
        lf_list = []
        mf_list = []
        hf_list = []
        for b in range(B):
            x_slice = x[b]
            x_norm = (x_slice - x_slice.mean()) / x_slice.std() if x_slice.numel() > 0 else x_slice
            fft_x = fft2(x_norm)
            magnitude = torch.sqrt(fft_x.real**2 + fft_x.imag**2)
            
            total_pixels = H * W
            lf_pixels = int(self.ratio[0] * total_pixels // self.total)
            mf_pixels = int(self.ratio[1] * total_pixels // self.total)
            hf_pixels = total_pixels - lf_pixels - mf_pixels
            
            lf = magnitude[:, :lf_pixels, :]
            mf = magnitude[:, lf_pixels:lf_pixels+mf_pixels, :]
            hf = magnitude[:, lf_pixels+mf_pixels:, :]
            
            def invert(freq_part):
                if freq_part.size(-1) == 0:
                    return torch.zeros_like(x_slice)
                inv_fft = ifft2(freq_part).real
                inv_fft = (inv_fft - inv_fft.mean()) / inv_fft.std() if inv_fft.numel() > 0 else inv_fft
                return inv_fft.clamp(0, 1)
            
            lf_inv = invert(lf)
            mf_inv = invert(mf)
            hf_inv = invert(hf)
            
            lf_list.append(lf_inv)
            mf_list.append(mf_inv)
            hf_list.append(hf_inv)
        
        return (
            torch.stack(lf_list, dim=0),
            torch.stack(mf_list, dim=0),
            torch.stack(hf_list, dim=0)
        )

class CrossDomainAttention(nn.Module):
    """空间域-频域双向注意力机制"""
    def __init__(self, in_channels):
        super().__init__()
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, in_channels, 1)
        )
        self.freq_proj = nn.Sequential(
            nn.Conv2d(in_channels, 256, 1),
            nn.ReLU(),
            nn.Conv2d(256, in_channels, 1)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, spatial, freq):
        """
        输入：
        - spatial: (B, C_s, H, W)
        - freq: (B, C_f, H, W)
        输出：
        - attention_s2f: (B, 1, H, W) 空间到频域的注意力
        - attention_f2s: (B, 1, H, W) 频域到空间的注意力
        """
        # 投影到联合空间
        proj_s = self.spatial_proj(spatial)
        proj_f = self.freq_proj(freq)
        
        # 注意力计算
        sim_s2f = F.cosine_similarity(proj_s, proj_f, dim=1).squeeze(1)
        sim_f2s = F.cosine_similarity(proj_f, proj_s, dim=1).squeeze(1)
        
        # 形状调整
        attention_s2f = self.sigmoid(sim_s2f).unsqueeze(1).unsqueeze(1)
        attention_f2s = self.sigmoid(sim_f2s).unsqueeze(1).unsqueeze(1)
        
        return attention_s2f, attention_f2s

class DomainInteractionNet(nn.Module):
    """空间域-频域交互网络（输入Layer1和Layer3，输出Layer3维度）"""
    def __init__(self):
        super().__init__()
        self.fft_layer = FFTLayer(ratio=(3,4,3))
        self.cross_att = CrossDomainAttention(256)
        self.freq_fusion = nn.Sequential(
            nn.Conv2d(256 * 3, 512, 1),
            nn.ReLU(),
            nn.Conv2d(512, 1024, 1)
        )
        self.spatial_fusion = nn.Sequential(
            nn.Conv2d(1024 * 2, 512, 1),
            nn.ReLU(),
            nn.Conv2d(512, 1024, 1)
        )
        self.adaptation = nn.Sequential(
            nn.BatchNorm2d(1024),
            nn.ReLU()
        )
    
    def forward(self, layer1, layer3):
        """
        输入：
        - layer1: (B, 256, H, W)
        - layer3: (B, 1024, H, W)
        输出：
        - fused: (B, 1024, H, W)
        """
        # 步骤1：频域分解
        lf, mf, hf = self.fft_layer(layer1)
        
        # 步骤2：双向跨域注意力
        att_s2f, att_f2s = self.cross_att(layer3, mf)  # 使用MF作为频域特征
        
        # 步骤3：频域特征增强
        # LF + HF通过注意力加权
        daf_fused = att_s2f * mf + (1 - att_s2f) * (hf + lf)
        
        # 步骤4：频域融合
        freq_output = self.freq_fusion(daf_fused)
        
        # 步骤5：空间域融合
        spatial_output = self.spatial_fusion([layer3, att_f2s * freq_output])
        
        # 步骤6：最终适应
        fused = self.adaptation(spatial_output)
        return fused

# 使用示例
if __name__ == "__main__":
    B, H, W = 4, 64, 64
    layer1 = torch.randn(B, 256, H, W)
    layer3 = torch.randn(B, 1024, H, W)
    
    net = DomainInteractionNet()
    fused = net(layer1, layer3)