import torch
import torch.nn as nn
from einops import rearrange


class DomainAdaptiveModule(nn.Module):
    def __init__(self, input_dim, beta_s=1.0, beta_t=1.0):
        super().__init__()
        self.softmax = nn.Softmax(-1)
        self.beta_s = beta_s
        self.beta_t = beta_t
        self.scale = 0.1  # 缩放因子，用于控制注意力权重的范围

        # 共享权重的投影层
        self.pre_project = nn.Sequential(
            nn.Linear(input_dim, input_dim // 8),
            nn.BatchNorm1d(input_dim // 8),
            nn.ReLU(inplace=True),
            
            nn.Linear(input_dim // 8, input_dim // 8),
            nn.BatchNorm1d(input_dim // 8),
            nn.ReLU(inplace=True),
            
            nn.Linear(input_dim // 8, input_dim * 3)  # 输出 Q, K, V
        )

        # 后处理投影层
        self.post_project = nn.Sequential(
            nn.Linear(input_dim, input_dim)
        )

    def forward(self, source_features, target_bank):
        """
        source_features: 源域特征 (batch, C)
        target_bank: 目标域特征库 (N, C)
        """
        # 投影源域特征和目标域特征库
        out_source = self.pre_project(source_features)  # (batch, 3 * C)
        out_target = self.pre_project(target_bank)  # (N, 3 * C)

        # 分解为 Q, K, V
        q_source, k_source, v_source = tuple(rearrange(out_source, 'b (d k) -> k b d', k=3))
        q_target, k_target, v_target = tuple(rearrange(out_target, 'b (d k) -> k b d', k=3))

        # 计算注意力权重
        attn_weights = self.softmax(self.scale * q_source @ k_target.permute(1, 0))  # (batch, N)

        # 加权求和
        enhanced_features = source_features + self.post_project(attn_weights @ v_target)  # (batch, C)

        # 归一化
        enhanced_features = enhanced_features / enhanced_features.norm(dim=-1, keepdim=True)

        return enhanced_features
    
    