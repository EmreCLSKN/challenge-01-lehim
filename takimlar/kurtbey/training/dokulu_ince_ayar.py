# 2. tur: son modelin (devam/epoch_16) ağırlıklarından, eski veri + dokulu odalar (training/README.md,
# "Dokulu odalar") ile 10 epoch ince ayar. <EGITIM> yerine modelmaker'ın eğitim klasörünü,
# <VERI> yerine modelmaker'ın dataset klasörünü yazın. instances_*_v2.json dosyaları, dokulu odaların
# goruntuleri train/ ve val/ klasorlerine eklenerek (oda bazında %85 / %15) üretilir.
_base_ = ['<EGITIM>/yolox_nano_lite.py']
work_dir = '<EGITIM>/dokulu'
load_from = '<EGITIM>/devam/epoch_16.pth'
resume = False
max_epochs = 10
train_cfg = dict(max_epochs=10, type='EpochBasedTrainLoop', val_interval=1)
optim_wrapper = dict(optimizer=dict(lr=3.0e-4))
param_scheduler = [
    dict(type='CosineAnnealingLR', T_max=10, begin=0, end=10, eta_min=2.0e-5, by_epoch=True, convert_to_iter_based=True),
]
custom_hooks = [
    dict(num_last_epochs=10, priority=48, type='YOLOXModeSwitchHook'),   # mozaik/mixup kapalı
    dict(priority=48, type='SyncNormHook'),
    dict(ema_type='ExpMomentumEMA', momentum=0.0001, priority=49, strict_load=False, type='EMAHook', update_buffers=True),
]
train_dataloader = dict(num_workers=2, dataset=dict(dataset=dict(ann_file='<VERI>/annotations/instances_train_v2.json')))
val_dataloader = dict(num_workers=1, dataset=dict(ann_file='<VERI>/annotations/instances_val_v2.json'))
test_dataloader = dict(num_workers=1, dataset=dict(ann_file='<VERI>/annotations/instances_val_v2.json'))
val_evaluator = dict(ann_file='<VERI>/annotations/instances_val_v2.json')
test_evaluator = dict(ann_file='<VERI>/annotations/instances_val_v2.json')
