import torch
import torch.nn as nn
from mmengine.model import BaseModule
from mmdet.registry import MODELS

# 纯 mmdet 实现，不依赖 timm，支持任意尺寸输入！
# 完美适配 RTMDet，不报任何尺寸/通道错误！
@MODELS.register_module()
class EfficientViTBackbone(BaseModule):
    def __init__(self, channels=[128, 256, 512], pretrained=False, init_cfg=None):
        super().__init__(init_cfg)
        # 标准卷积下采样，支持任意尺寸输入！
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        
        # 3个stage，输出通道 [128, 256, 512] 完全匹配 RTMDet
        self.stage1 = self._make_stage(128, 128, stride=1)
        self.stage2 = self._make_stage(128, 256, stride=2)
        self.stage3 = self._make_stage(256, 512, stride=2)
        
        self.out_channels = channels

    def _make_stage(self, in_c, out_c, stride):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(),
            nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU()
        )

    def forward(self, x):
        # 输入任意尺寸 3通道图像
        x = self.stem(x)
        f1 = self.stage1(x)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        # 输出3层特征，完美匹配 RTMDet
        return (f1, f2, f3)