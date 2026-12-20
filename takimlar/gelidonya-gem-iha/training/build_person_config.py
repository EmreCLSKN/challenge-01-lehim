"""Build a resolved TI YOLOX-S-Lite config for the curated person dataset."""

from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path

from mmengine.config import Config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    data_root = Path(
        os.environ.get(
            "PERSON_DATA_ROOT",
            str(Path.home() / "datasets" / "person_detection_v1"),
        )
    ).resolve()
    work_dir = Path(
        os.environ.get(
            "PERSON_WORK_DIR",
            str(Path.home() / "training_runs" / "person-yolox-s-lite-20261218"),
        )
    ).resolve()
    pretrained = Path(
        os.environ.get("PERSON_PRETRAINED", str(work_dir / "pretrained_compatible.pth"))
    ).resolve()
    sanity_mode = os.environ.get("PERSON_SANITY", "0").lower() in {"1", "true", "yes"}

    base_config = args.base_config.resolve()
    if not base_config.is_file():
        raise FileNotFoundError(f"TI base config not found: {base_config}")
    for split in ("train", "val", "test"):
        annotation_file = data_root / "annotations" / f"instances_{split}.json"
        if not annotation_file.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {annotation_file}")

    cfg = Config.fromfile(base_config)
    classes = ("person",)

    cfg.model.bbox_head.num_classes = len(classes)
    cfg.work_dir = str(work_dir)
    cfg.load_from = str(pretrained)
    cfg.resume = False
    cfg.export_onnx_model = False

    train_dataset = cfg.train_dataloader.dataset.dataset
    train_dataset.data_root = str(data_root) + "/"
    train_dataset.ann_file = "annotations/instances_train.json"
    train_dataset.data_prefix.img = "train/"
    train_dataset.metainfo = dict(classes=classes)
    cfg.train_dataloader.batch_size = 4
    cfg.train_dataloader.num_workers = 2
    cfg.train_dataloader.persistent_workers = True

    cfg.val_dataloader.batch_size = 1
    cfg.val_dataloader.num_workers = 2
    cfg.val_dataloader.persistent_workers = True
    cfg.val_dataloader.dataset.data_root = str(data_root) + "/"
    cfg.val_dataloader.dataset.ann_file = "annotations/instances_val.json"
    cfg.val_dataloader.dataset.data_prefix.img = "val/"
    cfg.val_dataloader.dataset.metainfo = dict(classes=classes)
    cfg.val_evaluator.ann_file = str(data_root / "annotations" / "instances_val.json")
    cfg.val_evaluator.classwise = True

    cfg.test_dataloader = copy.deepcopy(cfg.val_dataloader)
    cfg.test_dataloader.dataset.ann_file = "annotations/instances_test.json"
    cfg.test_dataloader.dataset.data_prefix.img = "test/"
    cfg.test_dataloader.dataset.test_mode = True
    cfg.test_evaluator = copy.deepcopy(cfg.val_evaluator)
    cfg.test_evaluator.ann_file = str(data_root / "annotations" / "instances_test.json")

    cfg.default_hooks.checkpoint.interval = 1
    cfg.default_hooks.checkpoint.max_keep_ckpts = 3
    cfg.default_hooks.checkpoint.save_best = "coco/bbox_mAP_50"
    cfg.default_hooks.checkpoint.rule = "greater"
    cfg.default_hooks.logger.interval = 50
    cfg.optim_wrapper.optimizer.lr = 0.0005

    max_epochs = 2 if sanity_mode else 50
    num_last_epochs = 1 if sanity_mode else 15
    warmup_epochs = 1 if sanity_mode else 2
    patience = 2 if sanity_mode else 10
    min_epochs = 2 if sanity_mode else 40
    cfg.max_epochs = max_epochs
    cfg.num_last_epochs = num_last_epochs
    cfg.train_cfg.max_epochs = max_epochs
    cfg.train_cfg.val_interval = 1

    cosine_end = max_epochs - num_last_epochs
    schedules = [
        dict(
            type="mmdet.QuadraticWarmupLR",
            by_epoch=True,
            begin=0,
            end=warmup_epochs,
            convert_to_iter_based=True,
        )
    ]
    if cosine_end > warmup_epochs:
        schedules.append(
            dict(
                type="CosineAnnealingLR",
                eta_min=0.0005 * 0.05,
                begin=warmup_epochs,
                T_max=cosine_end - warmup_epochs,
                end=cosine_end,
                by_epoch=True,
                convert_to_iter_based=True,
            )
        )
    schedules.append(
        dict(
            type="ConstantLR",
            by_epoch=True,
            factor=1,
            begin=cosine_end,
            end=max_epochs,
        )
    )
    cfg.param_scheduler = schedules

    custom_hooks = [
        hook
        for hook in cfg.custom_hooks
        # One EMA hook must own the validation-time parameter swap. Inherited
        # EMA hooks would otherwise swap weights a second time and interfere
        # with restoring the training model after validation.
        if hook.get("type") not in {"ValidationPatienceHook", "EMAHook"}
    ]
    for hook in custom_hooks:
        if hook.get("type") == "YOLOXModeSwitchHook":
            # The TI hook uses one-based epoch logic. Keep all augmentations
            # active for sanity epoch 1 and switch them off only in epoch 2.
            hook.num_last_epochs = 0 if sanity_mode else num_last_epochs
    custom_hooks.append(
        dict(
            type="EMAHook",
            ema_type="ExponentialMovingAverage",
            momentum=0.0002,
            update_buffers=True,
            priority=49,
        )
    )
    custom_hooks.append(
        dict(
            type="ValidationPatienceHook",
            metric="coco/bbox_mAP_50",
            patience=patience,
            min_epochs=min_epochs,
            min_delta=0.001,
            priority="LOW",
        )
    )
    cfg.custom_imports = dict(imports=["ti_early_stop"], allow_failed_imports=False)
    cfg.custom_hooks = custom_hooks

    args.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.dump(args.output)
    print(f"Resolved config: {args.output}")
    print(f"Dataset: {data_root}")
    print(f"Work directory: {work_dir}")
    print(f"Classes: {classes}")
    print(f"Epochs: {max_epochs}; batch size: {cfg.train_dataloader.batch_size}; sanity: {sanity_mode}")
    print("Validation: class-wise COCO bbox metrics after every epoch")


if __name__ == "__main__":
    main()

