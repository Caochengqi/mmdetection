import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm(nn.Module):
    """
    支持 channels_first ([N, C, H, W]) 和 channels_last ([N, H, W, C]) 两种格式的 LayerNorm。
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        # 可学习的缩放参数 γ 和偏移参数 β
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.channel_format = data_format
        if self.channel_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError("仅支持 'channels_last' 或 'channels_first'")
        # 用于 F.layer_norm 的 normalized_shape 必须是 tuple
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.channel_format == "channels_last":
            # 使用 PyTorch 内置的 layer_norm（适用于 [N, H, W, C]）
            return F.layer_norm(x, self.normalized_shape, self.gamma, self.beta, self.eps)
        else:
            # 手动实现 channels_first 的 LayerNorm（[N, C, H, W]）
            # 在通道维度（dim=1）上计算均值和方差
            chan_mean = x.mean(dim=1, keepdim=True)  # [N, 1, H, W]
            chan_var = (x - chan_mean).pow(2).mean(dim=1, keepdim=True)  # [N, 1, H, W]
            # 归一化
            x_norm = (x - chan_mean) / torch.sqrt(chan_var + self.eps)

            # 应用可学习参数：γ 和 β 需要扩展到 [C, 1, 1] 以匹配 [N, C, H, W]
            return self.gamma[:, None, None] * x_norm + self.beta[:, None, None]


class MRFA(nn.Module):
    def __init__(self, c1,c2,conv_cfg=None, norm_cfg=None, act_cfg=None, init_cfg=None,**kwargs):
        super().__init__()
        if c1==c2:
            self.conv=nn.Identity()
        else:
            self.conv = nn.Conv2d(c1, c2, kernel_size=1, padding=0)
        self.channels_total = c2  # 输入通道总数 C

        # ========== 第一阶段：处理前 1/4 通道，输出 C/2 = C/4 + C/4 ==========
        self.ln_stage1 = LayerNorm(c2, eps=1e-6, data_format="channels_first")

        # 上下文分支：对第一个四分块进行 1x1 升维 + GELU + 7x7 深度卷积（扩大感受野）
        self.ctx_branch_s1 = nn.Sequential(
            nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c2 // 4, c2 // 4, kernel_size=7, padding=3, groups=c2 // 4)
        )

        # 门控分支：生成与上下文特征同尺寸的门控权重（逐通道调制）
        self.gate_branch_s1 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1)
        # 门控后线性投影（无激活）
        self.post_gate_s1 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1)

        # 对第二个四分块进行预处理和 3x3 深度卷积细化
        self.prep_quarter2 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1)
        self.refine3x3_s1 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=3, padding=1, groups=c2 // 4)

        # ========== 第二阶段：融合前两个四分块 + 第三个四分块，输出 3C/4 = C/4 + C/2 ==========
        self.ln_stage2 = LayerNorm(c2 // 2, eps=1e-6, data_format="channels_first")
        self.ctx_branch_s2 = nn.Sequential(
            nn.Conv2d(c2 // 2, c2 // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c2 // 2, c2 // 2, kernel_size=9, padding=4, groups=c2 // 2)
        )
        self.gate_branch_s2 = nn.Conv2d(c2 // 2, c2 // 2, kernel_size=1)
        self.post_gate_s2 = nn.Conv2d(c2 // 2, c2 // 2, kernel_size=1)

        # 对第三个四分块进行预处理和细化
        self.prep_quarter3 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1)
        self.refine3x3_s2 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=3, padding=1, groups=c2 // 4)
        # 将第二阶段的上下文特征（C/2）投影到 C/4，以便与第三个四分块相加
        self.proj_ctx_to_q3 = nn.Conv2d(c2 // 2, c2 // 4, kernel_size=1)

        # ========== 第三阶段：融合前三部分 + 第四个四分块，输出完整 C 通道 ==========
        self.ln_stage3 = LayerNorm(c2 * 3 // 4, eps=1e-6, data_format="channels_first")
        self.ctx_branch_s3 = nn.Sequential(
            nn.Conv2d(c2 * 3 // 4, c2 * 3 // 4, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c2 * 3 // 4, c2 * 3 // 4, kernel_size=11, padding=5, groups=c2 * 3 // 4)
        )
        self.gate_branch_s3 = nn.Conv2d(c2 * 3 // 4, c2 * 3 // 4, kernel_size=1)
        self.post_gate_s3 = nn.Conv2d(c2 * 3 // 4, c2 * 3 // 4, kernel_size=1)

        # 对第四个四分块进行预处理和细化
        self.prep_quarter4 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=1)
        self.refine3x3_s3 = nn.Conv2d(c2 // 4, c2 // 4, kernel_size=3, padding=1, groups=c2 // 4)
        # 将第三阶段的上下文特征（3C/4）投影到 C/4，以便与第四个四分块相加
        self.proj_ctx_to_q4 = nn.Conv2d(c2 * 3 // 4, c2 // 4, kernel_size=1)

    def forward(self, x):
        x=self.conv(x)
        # 第一阶段归一化
        x = self.ln_stage1(x)
        # 将输入通道均分为 4 份，每份 C/4
        quarters = torch.split(x, self.channels_total // 4, dim=1)  # [B, C/4, H, W] × 4

        # ---------------- 第一阶段：融合 quarters[0] 和 quarters[1] ----------------
        # 上下文特征：从 quarters[0] 提取大感受野信息
        ctx_feat = self.ctx_branch_s1(quarters[0])
        # 门控调制：用 quarters[0] 生成门控权重，调制 ctx_feat
        gated_feat = ctx_feat * self.gate_branch_s1(quarters[0])
        gated_feat = self.post_gate_s1(gated_feat)
        # 处理 quarters[1]：先 1x1 卷积，再 3x3 深度卷积细化，并加上原始 ctx_feat（残差）
        s1_q2 = self.refine3x3_s1(self.prep_quarter2(quarters[1]))
        s1_q2 = s1_q2 + ctx_feat
        # 拼接：细化后的 q2 + 门控调制特征 → C/2
        s1_out = torch.cat((s1_q2, gated_feat), dim=1)

        # ---------------- 第二阶段：引入 quarters[2] ----------------
        s1_out = self.ln_stage2(s1_out)
        # 从 C/2 特征中提取更大感受野（9x9）上下文
        ctx_feat = self.ctx_branch_s2(s1_out)
        gated_feat = ctx_feat * self.gate_branch_s2(s1_out)
        gated_feat = self.post_gate_s2(gated_feat)
        # 处理 quarters[2]
        s2_q3 = self.refine3x3_s2(self.prep_quarter3(quarters[2]))
        # 将 ctx_feat 投影到 C/4 后与 q3 相加
        s2_q3 = s2_q3 + self.proj_ctx_to_q3(ctx_feat)
        # 拼接：q3 + 门控特征（C/2）→ 3C/4
        s2_out = torch.cat((s2_q3, gated_feat), dim=1)

        # ---------------- 第三阶段：引入 quarters[3] ----------------
        s2_out = self.ln_stage3(s2_out)
        # 从 3C/4 特征中提取最大感受野（11x11）上下文
        ctx_feat = self.ctx_branch_s3(s2_out)
        gated_feat = ctx_feat * self.gate_branch_s3(s2_out)
        gated_feat = self.post_gate_s3(gated_feat)
        # 处理 quarters[3]
        s3_q4 = self.refine3x3_s3(self.prep_quarter4(quarters[3]))
        s3_q4 = s3_q4 + self.proj_ctx_to_q4(ctx_feat)
        # 拼接：q4 + 门控特征（3C/4）→ 完整 C 通道
        s3_out = torch.cat((s3_q4, gated_feat), dim=1)

        return s3_out


# 测试代码
if __name__ == '__main__':
    input = torch.randn(1, 16, 64, 64)  # [B, C=32, H=64, W=64]
    model = MRFA(c1=16, c2=32)
    output = model(input)
    print("输入张量形状:", input.shape)
    print("输出张量形状:", output.shape)

