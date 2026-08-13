# ============================================================
# Adaptive Spatial-Frequency Enhancement Module (ASFEM)
# Improved Version for RTMDet
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmengine.model import BaseModule


# ============================================================
# Scharr Edge Extraction
# ============================================================
class ScharrConv(nn.Module):
    """
    Fixed Scharr Edge Extraction
    """

    def __init__(self, channels):
        super().__init__()

        scharr_kernel_x = np.array([
            [3, 0, -3],
            [10, 0, -10],
            [3, 0, -3]
        ], dtype=np.float32)

        scharr_kernel_y = np.array([
            [3, 10, 3],
            [0, 0, 0],
            [-3, -10, -3]
        ], dtype=np.float32)

        kernel_x = torch.tensor(
            scharr_kernel_x).float().view(1, 1, 3, 3)

        kernel_y = torch.tensor(
            scharr_kernel_y).float().view(1, 1, 3, 3)

        self.register_buffer(
            'kernel_x',
            kernel_x.repeat(channels, 1, 1, 1)
        )

        self.register_buffer(
            'kernel_y',
            kernel_y.repeat(channels, 1, 1, 1)
        )

        self.channels = channels

    def forward(self, x):

        grad_x = F.conv2d(
            x,
            self.kernel_x,
            padding=1,
            groups=self.channels
        )

        grad_y = F.conv2d(
            x,
            self.kernel_y,
            padding=1,
            groups=self.channels
        )

        edge = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

        return edge


# ============================================================
# Channel Attention
# ============================================================
class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        hidden = max(channels // reduction, 8)

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.attn = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):

        w = self.avgpool(x)
        w = self.attn(w)

        return x * w


# ============================================================
# Spatial Branch
# ============================================================
class SpatialBranch(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.edge_detect = ScharrConv(channels)

        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
        )

        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),

            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),

            nn.Conv2d(channels, channels, 1)
        )

        self.attn = ChannelAttention(channels)

    def forward(self, x):

        edge_feat = self.edge_detect(x)
        edge_feat = self.edge_conv(edge_feat)

        spatial_feat = self.spatial_conv(x)

        out = spatial_feat + edge_feat
        out = self.attn(out)

        return out


# ============================================================
# Frequency Branch
# ============================================================
class FrequencyBranch(nn.Module):

    def __init__(self, channels, reduction=4):
        super().__init__()

        hidden = max(channels // reduction, 16)

        # Frequency projection
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, channels * 2, 1)
        )

        # Frequency attention
        self.freq_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4, channels * 2, 1),
            nn.Sigmoid()
        )

        self.post_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

        self.channels = channels

    def forward(self, x):

        B, C, H, W = x.shape

        # FFT
        x_fft = torch.fft.rfft2(x, norm='ortho')

        real = x_fft.real
        imag = x_fft.imag

        freq = torch.cat([real, imag], dim=1)

        # Frequency modulation
        freq_feat = self.freq_proj(freq)

        attn = self.freq_attn(freq_feat)

        freq_feat = freq_feat * attn

        # Restore complex spectrum
        real_part = freq_feat[:, :C]
        imag_part = freq_feat[:, C:]

        complex_map = torch.complex(real_part, imag_part)

        # IFFT
        out = torch.fft.irfft2(
            complex_map,
            s=(H, W),
            norm='ortho'
        )

        out = self.post_conv(out)

        return out


# ============================================================
# Adaptive Fusion
# ============================================================
class AdaptiveFusion(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.weight_generator = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),

            nn.Conv2d(channels * 2, channels // 4, 1),
            nn.SiLU(inplace=True),

            nn.Conv2d(channels // 4, 2, 1),
            nn.Softmax(dim=1)
        )

        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, spatial_feat, freq_feat):

        fusion_feat = torch.cat(
            [spatial_feat, freq_feat],
            dim=1
        )

        weights = self.weight_generator(fusion_feat)

        alpha = weights[:, 0:1]
        beta = weights[:, 1:2]

        out = alpha * spatial_feat + beta * freq_feat

        out = self.proj(out)

        return out


# ============================================================
# ASFEM Main Module
# ============================================================
class ASFEM(BaseModule):
    """
    Adaptive Spatial-Frequency Enhancement Module

    Features:
    - Edge-aware enhancement
    - Frequency-domain modeling
    - Adaptive spatial-frequency fusion
    - Lightweight design for RTMDet
    """

    def __init__(self, channels):
        super().__init__()

        self.spatial_branch = SpatialBranch(channels)

        self.freq_branch = FrequencyBranch(channels)

        self.fusion = AdaptiveFusion(channels)

        self.final_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):

        identity = x

        spatial_feat = self.spatial_branch(x)

        freq_feat = self.freq_branch(x)

        out = self.fusion(
            spatial_feat,
            freq_feat
        )

        out = self.final_proj(out)

        out = out + identity

        return self.act(out)


# ============================================================
# Lightweight Version
# ============================================================
class LightASFEM(BaseModule):

    def __init__(self, channels):
        super().__init__()

        self.edge_detect = ScharrConv(channels)

        self.edge_conv = nn.Conv2d(
            channels,
            channels,
            3,
            padding=1,
            groups=channels
        )

        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )

    def forward(self, x):

        identity = x

        edge = self.edge_detect(x)
        edge = self.edge_conv(edge)

        out = torch.cat([x, edge], dim=1)

        out = self.fusion(out)

        return out + identity


__all__ = [
    'ASFEM',
    'LightASFEM'
]