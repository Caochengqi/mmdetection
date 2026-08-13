# dataset settings
dataset_type = 'CocoDataset'
data_root = '/mnt/disk3/caochengqi/Datasets/ours/rtmdet/'
metainfo = {
        'classes':
        # ('eosinophil', 'lymphocyte', 'monocyte', 'neutrophil', 'blast', 'reactive lymphocyte'),
        ('neutrophil', 'lymphocyte', 'reactive lymphocyte', 'monocyte', 'eosinophil', 'blast'),
        # palette is a list of color tuples, which is used for visualization.
        'palette':
        [(220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230), (106, 0, 228),
         (0, 60, 100)]
}

backend_args = None

train_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    # If you don't have a gt annotation, delete the pipeline
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

# 验证流水线（如果测试集没有标注，测试流水线应该不同）
val_pipeline = [
    dict(type='LoadImageFromFile', backend_args=backend_args),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]

train_dataloader = dict(
    batch_size=2,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/instances_train2017.json',
        metainfo=metainfo,
        data_prefix=dict(img='train2017/'),
        filter_cfg=dict(filter_empty_gt=True, min_size=32),
        pipeline=train_pipeline,
        backend_args=backend_args))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/instances_val2017.json',
        metainfo=metainfo,
        data_prefix=dict(img='val2017/'),
        test_mode=True,
        pipeline=val_pipeline,
        backend_args=backend_args))

# 修改：测试集使用独立的数据加载器
test_dataloader = dict(
    batch_size=64,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        ann_file='annotations/instances_test2017.json',  # 你的测试集标注文件
        metainfo=metainfo,
        data_prefix=dict(img='test2017/'),  # 你的测试集图片目录
        test_mode=True,
        pipeline=test_pipeline,
        backend_args=backend_args))

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_val2017.json',
    metric='bbox',
    format_only=False,
    classwise=True,
    proposal_nums=(1, 10, 100),
    backend_args=backend_args)

# 修改：测试评估器使用测试集的标注
test_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/instances_test2017.json',  # 你的测试集标注文件
    metric='bbox',
    format_only=False,
    classwise=True,
    proposal_nums=(1, 10, 100),
    backend_args=backend_args)

# test_evaluator = dict(
#     type='CocoMetric',
#     ann_file=data_root + 'annotations/instances_test2017.json',  # 你的测试集标注文件
#     metric='bbox',
#     format_only=True,
#     outfile_prefix='/mnt/disk3/caochengqi/mmdetection/precision')