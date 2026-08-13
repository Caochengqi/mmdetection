import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn as nn

class IPFA(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(IPFA, self).__init__()
        self.conv3 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, stride=1)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(4 * in_channels, out_channels, kernel_size=1)
        self.conv1 = nn.Conv2d(4 * in_channels, out_channels, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        # Step 1: 3x3 conv
        y = self.conv3(x)  # [B, C, H, W]
        y = self.bn1(y)
        y = self.act(y)
        # Step 2: 2x2x2 subsampling in H, W, C
        # Split along channel first
        c_half = y.shape[1] // 2
        y0 = y[:, :c_half, :, :]   # f_*_0
        y1 = y[:, c_half:, :, :]   # f_*_1

        # Split along H and W (take even and odd indices)
        f000 = y0[:, :, 0::2, 0::2]
        f001 = y1[:, :, 0::2, 0::2]
        f010 = y0[:, :, 0::2, 1::2]
        f011 = y1[:, :, 0::2, 1::2]
        f100 = y0[:, :, 1::2, 0::2]
        f101 = y1[:, :, 1::2, 0::2]
        f110 = y0[:, :, 1::2, 1::2]
        f111 = y1[:, :, 1::2, 1::2]

        # Step 3: Concat along channel dim
        concat_feats = torch.cat([f000, f001, f100, f101, f010, f011, f110, f111], dim=1)

        # Step 4: 1x1 conv
        out = self.conv1(concat_feats)
        out = self.bn2(out)
        out = self.act(out)
        return out

if __name__ == "__main__":
    # 创建测试输入
    batch_size, channels, height, width = 4, 64, 32, 32
    x = torch.randn(batch_size, channels, height, width)

    # 测试 IPFA模块
    slcam = IPFA(channels, channels)
    out = slcam(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {out.shape}")



