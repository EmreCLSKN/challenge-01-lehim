# 24. epoch'ta kesilen eğitimin kalan 16 epoch'unu eğiten mmengine yapılandırması.
# <EGITIM> yerine modelmaker'ın eğitim klasörünü yazın:
#   edgeai-modelmaker/data/projects/ev_durum/run/ev_durum/yolox_nano_lite/training
# Orijinal planın 25-40. epoch kısmıyla aynıdır: kosinüs lr 6e-4 -> 1e-4, sonra sabit 1e-4, mozaik/mixup kapalı.
_base_ = ['<EGITIM>/yolox_nano_lite.py']
work_dir = '<EGITIM>/devam'
load_from = '<EGITIM>/epoch_24.pth'
resume = False
max_epochs = 16
train_cfg = dict(max_epochs=16, type='EpochBasedTrainLoop', val_interval=1)
optim_wrapper = dict(optimizer=dict(lr=6.0e-4))
param_scheduler = [
    dict(type='CosineAnnealingLR', T_max=11, begin=0, end=11, eta_min=1.0e-4, by_epoch=True, convert_to_iter_based=True),
    dict(type='ConstantLR', begin=11, end=16, factor=1, by_epoch=True),
]
custom_hooks = [
    # num_last_epochs=15: ilk epoch'tan itibaren mozaik/mixup kapalı, L1 kaybı açık
    dict(num_last_epochs=15, priority=48, type='YOLOXModeSwitchHook'),
    dict(priority=48, type='SyncNormHook'),
    dict(ema_type='ExpMomentumEMA', momentum=0.0001, priority=49, strict_load=False, type='EMAHook', update_buffers=True),
]
train_dataloader = dict(num_workers=2)
val_dataloader = dict(num_workers=1)
test_dataloader = dict(num_workers=1)
