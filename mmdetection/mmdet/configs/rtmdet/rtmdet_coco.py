# Copyright (c) OpenMMLab. All rights reserved.

# Please refer to https://mmengine.readthedocs.io/en/latest/advanced_tutorials/config.html#a-pure-python-style-configuration-file-beta for more details. # noqa
# mmcv >= 2.0.1
# mmengine >= 0.8.0

from mmengine.config import read_base

with read_base():
    from .._base_.default_runtime import *
    from .._base_.schedules.schedule_1x import *
    from .._base_.datasets.coco_detection import *
    from .rtmdet_tta import *

# 导入必要的模块（保持纯 Python 风格）
custom_imports = dict(imports=['mmdet'], allow_failed_imports=False)
default_scope = None

from mmcv.ops import nms
from mmcv.transforms.loading import LoadImageFromFile
from mmcv.transforms.processing import RandomResize
from mmengine.hooks.ema_hook import EMAHook
from mmengine.optim.optimizer.optimizer_wrapper import OptimWrapper
from mmengine.optim.scheduler.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.nn import SyncBatchNorm
from torch.nn.modules.activation import SiLU
from torch.optim.adamw import AdamW

from mmdet.datasets import CocoDataset
from mmdet.datasets.transforms.formatting import PackDetInputs
from mmdet.datasets.transforms.loading import LoadAnnotations
from mmdet.datasets.transforms.transforms import Pad, RandomCrop, RandomFlip, Resize, YOLOXHSVRandomAug
from mmdet.engine.hooks.pipeline_switch_hook import PipelineSwitchHook
from mmdet.models.backbones.cspnext import CSPNeXt
from mmdet.models.data_preprocessors.data_preprocessor import DetDataPreprocessor
from mmdet.models.dense_heads.rtmdet_head import RTMDetSepBNHead
from mmdet.models.detectors.rtmdet import RTMDet
from mmdet.models.layers.ema import ExpMomentumEMA
from mmdet.models.losses.gfocal_loss import QualityFocalLoss
from mmdet.models.losses.iou_loss import GIoULoss
from mmdet.models.necks.cspnext_pafpn import CSPNeXtPAFPN
from mmdet.models.task_modules.assigners.dynamic_soft_label_assigner import DynamicSoftLabelAssigner
from mmdet.models.task_modules.coders.distance_point_bbox_coder import DistancePointBBoxCoder
from mmdet.models.task_modules.prior_generators.point_generator import MlvlPointGenerator

# ==================== 基础设置（来自第一个配置） ====================
backend_args = None
data_root = '/run/user/0/ccq/Datasets/rtmdet/'   # 第一个配置中有末尾斜杠
work_dir = '/mnt/ccq/runs/rtmdet_1'              # 第一个配置的工作目录
classes = ('eosinophil', 'lymphocyte', 'monocyte', 'neutrophil',
           'blast', 'reactive lymphocyte')
metainfo = dict(classes=classes)
max_epochs = 300
stage2_num_epochs = 0          # 第一个配置没有第二阶段
base_lr = 0.001                # 第一个配置的原始学习率
interval = 10                  # 保存 checkpoint 间隔
val_interval = 10              # 第一个配置每 10 轮验证

# ==================== 预训练权重（无） ====================
load_from = None
# checkpoint 变量不再需要（未使用预训练）

# ==================== 模型配置（RTMDet-L） ====================
model = dict(
    type=RTMDet,
    data_preprocessor=dict(
        type=DetDataPreprocessor,
        mean=[103.53, 116.28, 123.675],
        std=[57.375, 57.12, 58.395],
        bgr_to_rgb=False,
        batch_augments=None),
    backbone=dict(
        type=CSPNeXt,
        arch='P5',
        expand_ratio=0.5,
        deepen_factor=1,          # L 模型
        widen_factor=1,
        channel_attention=True,
        use_depthwise=True,
        norm_cfg=dict(type=SyncBatchNorm),
        act_cfg=dict(type=SiLU, inplace=True)),
    neck=dict(
        type=CSPNeXtPAFPN,
        in_channels=[256, 512, 1024],
        out_channels=256,
        num_csp_blocks=3,
        expand_ratio=0.5,
        use_depthwise=True,
        norm_cfg=dict(type=SyncBatchNorm),
        act_cfg=dict(type=SiLU, inplace=True)),
    bbox_head=dict(
        type=RTMDetSepBNHead,
        num_classes=6,
        in_channels=256,
        stacked_convs=2,
        feat_channels=256,
        anchor_generator=dict(
            type=MlvlPointGenerator, offset=0, strides=[8, 16, 32]),
        bbox_coder=dict(type=DistancePointBBoxCoder),
        loss_cls=dict(
            type=QualityFocalLoss, use_sigmoid=True, beta=2.0,
            loss_weight=1.0),
        loss_bbox=dict(type=GIoULoss, loss_weight=2.0),
        with_objectness=False,
        exp_on_reg=True,          # L 模型为 True
        share_conv=True,
        pred_kernel_size=1,
        norm_cfg=dict(type=SyncBatchNorm),
        act_cfg=dict(type=SiLU, inplace=True)),
    train_cfg=dict(
        assigner=dict(type=DynamicSoftLabelAssigner, topk=13),
        allowed_border=-1,
        pos_weight=-1,
        debug=False),
    test_cfg=dict(
        nms_pre=30000,
        min_bbox_size=0,
        score_thr=0.001,
        nms=dict(type=nms, iou_threshold=0.65),
        max_per_img=300),
)

# ==================== 数据流水线（简单增广，输入 672） ====================
train_pipeline = [
    dict(type=LoadImageFromFile, backend_args=backend_args),
    dict(type=LoadAnnotations, with_bbox=True),
    dict(type=Resize, scale=(672, 672), keep_ratio=True),
    dict(type=RandomFlip, prob=0.5),
    dict(type=PackDetInputs)
]

# 第一个配置没有 stage2 流水线（因为 stage2_num_epochs=0，但为了完整性保留一个占位）
train_pipeline_stage2 = train_pipeline   # 实际上不会使用

test_pipeline = [
    dict(type=LoadImageFromFile, backend_args=backend_args),
    dict(type=Resize, scale=(672, 672), keep_ratio=True),
    dict(type=Pad, size=(672, 672), pad_val=dict(img=(114, 114, 114))),
    dict(type=LoadAnnotations, with_bbox=True),
    dict(
        type=PackDetInputs,
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

# ==================== 数据加载器 ====================
train_dataloader = dict(
    batch_size=24,                # 第一个配置 batch_size=24
    num_workers=4,
    batch_sampler=None,
    pin_memory=True,
    persistent_workers=True,
    dataset=dict(
        type=CocoDataset,
        data_root=data_root,
        ann_file='annotations/instances_train2017.json',
        data_prefix=dict(img='train2017/'),
        metainfo=metainfo,
        pipeline=train_pipeline,
        filter_cfg=dict(filter_empty_gt=False),   # 第一个配置中没有 min_size 过滤
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=24,
    num_workers=4,
    persistent_workers=True,
    dataset=dict(
        type=CocoDataset,
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        data_prefix=dict(img='val2017/'),
        metainfo=metainfo,
        pipeline=test_pipeline,
        test_mode=True,
        backend_args=backend_args),
    sampler=dict(type='DefaultSampler', shuffle=False),
    drop_last=False)

test_dataloader = val_dataloader

# ==================== 评估器 ====================
val_evaluator = dict(
    type='mmdet.evaluation.CocoMetric',
    ann_file=f'{data_root}annotations/instances_val2017.json',   # 注意 data_root 有斜杠
    metric='bbox',
    format_only=False,
    proposal_nums=(100, 1, 10),
    backend_args=backend_args)
test_evaluator = val_evaluator

# ==================== 训练配置 ====================
train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=val_interval,
    dynamic_intervals=[(max_epochs - stage2_num_epochs, 1)])   # 300-0=300，实际不会切换

# ==================== 优化器 ====================
optim_wrapper = dict(
    type=OptimWrapper,
    optimizer=dict(type=AdamW, lr=base_lr, weight_decay=0.05),
    paramwise_cfg=dict(
        norm_decay_mult=0, bias_decay_mult=0, bypass_duplicate=True))

# ==================== 学习率调度 ====================
param_scheduler = [
    dict(
        type=LinearLR,
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        type=CosineAnnealingLR,
        eta_min=base_lr * 0.05,   # 0.00005
        begin=150,
        end=max_epochs,
        T_max=150,
        by_epoch=True,
        convert_to_iter_based=True),
]

# ==================== 钩子 ====================
default_hooks.update(
    dict(
        checkpoint=dict(
            interval=interval,
            max_keep_ckpts=3),
        logger=dict(interval=50)))

custom_hooks = [
    dict(
        type=EMAHook,
        ema_type=ExpMomentumEMA,
        momentum=0.0002,
        update_buffers=True,
        priority=49),
    dict(
        type=PipelineSwitchHook,
        switch_epoch=max_epochs - stage2_num_epochs,   # 300
        switch_pipeline=train_pipeline_stage2)
]

# ==================== 可视化 ====================
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='mmdet.visualization.DetLocalVisualizer',
    vis_backends=vis_backends,
    name='visualizer')

# 可选：自动缩放学习率（保持禁用）
auto_scale_lr = dict(base_batch_size=16, enable=False)