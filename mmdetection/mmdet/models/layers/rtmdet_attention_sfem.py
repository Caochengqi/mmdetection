# rtmdet_attention_sfem.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule


class ScharrConv(nn.Module):
    """Scharr 边缘检测卷积（冻结）"""
    def __init__(self, channels):
        super().__init__()
        
        # Scharr 算子
        scharr_kernel_x = np.array([[3, 0, -3],
                                    [10, 0, -10],
                                    [3, 0, -3]], dtype=np.float32)
        
        scharr_kernel_y = np.array([[3, 10, 3],
                                    [0, 0, 0],
                                    [-3, -10, -3]], dtype=np.float32)
        
        # 转换为张量并复制到每个通道
        kernel_x = torch.tensor(scharr_kernel_x).float().view(1, 1, 3, 3)
        kernel_y = torch.tensor(scharr_kernel_y).float().view(1, 1, 3, 3)
        
        # 扩展为 groups=channels 的深度卷积核
        self.register_buffer('kernel_x', kernel_x.repeat(channels, 1, 1, 1))
        self.register_buffer('kernel_y', kernel_y.repeat(channels, 1, 1, 1))
        
        self.channels = channels
        
    def forward(self, x):
        # 使用深度卷积计算梯度
        grad_x = F.conv2d(x, self.kernel_x, padding=1, groups=self.channels)
        grad_y = F.conv2d(x, self.kernel_y, padding=1, groups=self.channels)
        
        # 边缘强度（简化计算）
        edge_magnitude = (grad_x.abs() + grad_y.abs()) / 2
        return edge_magnitude


class FreqBranch(nn.Module):
    """频域特征提取分支"""
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        
        # 频域特征投影
        self.freq_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # 频域后处理
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
    def forward(self, x):
        # FFT 变换
        x_fft = torch.fft.rfft2(x, norm='ortho')
        
        # 分离实部和虚部
        x_real = x_fft.real
        x_imag = x_fft.imag
        
        # 投影到特征空间
        x_freq = torch.cat([x_real, x_imag], dim=1)
        x_freq = self.freq_proj(x_freq)
        
        # 简单的频域调制
        x_freq_real = x_freq[:, :self.channels]
        x_freq_imag = x_freq[:, self.channels:]
        
        # 逆变换
        x_freq_complex = torch.complex(x_freq_real, x_freq_imag)
        x_out = torch.fft.irfft2(x_freq_complex, s=x.shape[2:], norm='ortho')
        
        return self.freq_conv(x_out)


class SpatialBranch(nn.Module):
    """空域特征提取分支（含边缘检测）"""
    def __init__(self, channels):
        super().__init__()
        
        # 边缘检测
        self.edge_detect = ScharrConv(channels)
        
        # 边缘增强卷积
        self.edge_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # 主路径卷积
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
    def forward(self, x):
        # 边缘特征
        edge_feat = self.edge_detect(x)
        edge_feat = self.edge_conv(edge_feat)
        
        # 空间特征
        spatial_feat = self.spatial_conv(x)
        
        # 融合边缘信息
        return spatial_feat + edge_feat


class FreqSpatial(BaseModule):
    """频率-空间融合模块"""
    def __init__(self, channels):
        super().__init__()
        
        # 空域分支
        self.spatial_branch = SpatialBranch(channels)
        
        # 频域分支
        self.freq_branch = FreqBranch(channels)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True)
        )
        
        # 最终投影
        self.proj = nn.Conv2d(channels, channels, 1)
        
    def forward(self, x):
        identity = x
        
        # 双分支并行
        spatial_out = self.spatial_branch(x)
        freq_out = self.freq_branch(x)
        
        # 融合
        out = torch.cat([spatial_out, freq_out], dim=1)
        out = self.fusion(out)
        
        # 残差连接
        return self.proj(out) + identity


class SFEM(BaseModule):
    """
    Spatial-Frequency Enhancement Module
    适配 RTMDet 的 CSRayer 注意力模块
    """
    def __init__(self, channels):
        super().__init__()
        self.freq_spatial = FreqSpatial(channels)
        
    def forward(self, x):
        return self.freq_spatial(x)


# 轻量级版本
class LightSFEM(BaseModule):
    """轻量级 SFEM，减少计算量"""
    def __init__(self, channels, reduction=2):
        super().__init__()
        
        reduced = channels // reduction
        
        # 简化的边缘检测
        self.edge_detect = ScharrConv(channels)
        self.edge_conv = nn.Conv2d(channels, channels, 3, padding=1)
        
        # 简化的频域分支（可选）
        self.use_freq = channels <= 256
        if self.use_freq:
            self.freq_proj = nn.Conv2d(channels * 2, reduced, 1)
            self.freq_restore = nn.Conv2d(reduced, channels, 1)
        
        # 融合
        self.fusion = nn.Conv2d(channels * 2, channels, 1)
        self.norm = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        identity = x
        
        # 边缘增强
        edge = self.edge_detect(x)
        edge = self.edge_conv(edge)
        
        # 频域（可选）
        if self.use_freq:
            x_fft = torch.fft.rfft2(x, norm='ortho')
            x_freq = torch.cat([x_fft.real, x_fft.imag], dim=1)
            x_freq = self.freq_proj(x_freq)
            x_freq = self.freq_restore(x_freq)
            x_freq = torch.fft.irfft2(torch.complex(x_freq[:, :self.channels], 
                                                     x_freq[:, self.channels:]), 
                                      s=x.shape[2:], norm='ortho')
            freq_out = x_freq
        else:
            freq_out = x
        
        # 融合
        out = torch.cat([edge, freq_out], dim=1)
        out = self.fusion(out)
        
        return self.norm(out + identity)


__all__ = ['SFEM', 'LightSFEM', 'FreqSpatial', 'ScharrConv']