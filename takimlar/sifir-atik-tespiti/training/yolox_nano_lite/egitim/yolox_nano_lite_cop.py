# YOLOX-nano-lite (TI edgeai-mmdetection) -> 5 sinif cop tespiti. COCO agirliklarindan ince ayar.
_base_ = '../araclar/edgeai-mmdetection/configs_edgeailite/yolox/yolox_nano_lite.py'
convert_to_lite_model = dict(model_surgery=1)
VERI = './veri/hazir/'
siniflar = ('teneke', 'pet_sise', 'kagit', 'karton_kutu', 'ambalaj')
meta = dict(classes=siniflar)
boyut = (640, 640)
TOPLAM, SON = 150, 15                 # toplam epoch, mozaiksiz son epoch
YIGIN = 32
LR = 0.01 * YIGIN / 64
model = dict(bbox_head=dict(num_classes=5))
load_from = './model/coco/yolox_nano_lite_416x416_20220214_checkpoint.pth'

train_pipeline = [
    dict(type='Mosaic', img_scale=boyut, pad_val=114.0),
    dict(type='RandomAffine', scaling_ratio_range=(0.5, 1.5), border=(-320, -320)),
    dict(type='YOLOXHSVRandomAug', hue_delta=8, saturation_delta=40, value_delta=40),   # IMX219 renk/pozlama farkina dayaniklilik
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomFlip', prob=0.3, direction='vertical'),       # robot kol kamerasi yukaridan bakar
    dict(type='Resize', scale=boyut, keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(4, 4), keep_empty=False),
    dict(type='PackDetInputs')]
_yukle = [dict(type='LoadImageFromFile'), dict(type='LoadAnnotations', with_bbox=True)]
train_dataloader = dict(_delete_=True, batch_size=YIGIN, num_workers=8, persistent_workers=True, pin_memory=True, drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='MultiImageMixDataset', pipeline=train_pipeline,
        dataset=dict(type='CocoDataset', metainfo=meta, data_root=VERI, ann_file='train.json', data_prefix=dict(img='gorsel/'),
                     pipeline=_yukle, filter_cfg=dict(filter_empty_gt=False, min_size=32))))
test_pipeline = [dict(type='LoadImageFromFile'), dict(type='Resize', scale=(416, 416), keep_ratio=True),
    dict(type='Pad', pad_to_square=True, pad_val=dict(img=(114.0, 114.0, 114.0))), dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))]
val_dataloader = dict(_delete_=True, batch_size=32, num_workers=3, persistent_workers=False, drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', metainfo=meta, data_root=VERI, ann_file='val.json', data_prefix=dict(img='gorsel/'), test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(_delete_=True, batch_size=32, num_workers=3, persistent_workers=False, drop_last=False, sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type='CocoDataset', metainfo=meta, data_root=VERI, ann_file='test.json', data_prefix=dict(img='gorsel/'), test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=VERI + 'val.json', metric='bbox', classwise=True)
test_evaluator = dict(_delete_=True, type='CocoMetric', ann_file=VERI + 'test.json', metric='bbox', classwise=True)
max_epochs, num_last_epochs = TOPLAM, SON
train_cfg = dict(max_epochs=TOPLAM, val_interval=5, dynamic_intervals=[(TOPLAM - SON, 1)])
optim_wrapper = dict(_delete_=True, type='AmpOptimWrapper', loss_scale='dynamic', optimizer=dict(type='SGD', lr=LR, momentum=0.9, weight_decay=5e-4, nesterov=True),
    paramwise_cfg=dict(norm_decay_mult=0., bias_decay_mult=0.), clip_grad=dict(max_norm=35))
param_scheduler = [dict(type='mmdet.QuadraticWarmupLR', by_epoch=True, begin=0, end=3, convert_to_iter_based=True),
    dict(type='CosineAnnealingLR', eta_min=LR * 0.05, begin=3, T_max=TOPLAM - SON - 3, end=TOPLAM - SON, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', by_epoch=True, factor=1, begin=TOPLAM - SON, end=TOPLAM)]
default_hooks = dict(checkpoint=dict(interval=1, max_keep_ckpts=2, save_best='coco/bbox_mAP_50', rule='greater'), logger=dict(interval=25))
custom_hooks = [dict(type='YOLOXModeSwitchHook', num_last_epochs=SON, skip_type_keys=('Mosaic', 'RandomAffine'), priority=48), dict(type='SyncNormHook', priority=48),
    dict(type='EMAHook', ema_type='ExpMomentumEMA', momentum=0.0002, update_buffers=True, priority=49)]
env_cfg = dict(cudnn_benchmark=False, mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0))
