"""edgeai-yolox için Sıfır Atık deneyi: yolox_s_ti_lite (ReLU, TIDL uyumlu) + 4 sınıf.
Kullanım: bu dosyayı edgeai-yolox/exps/default/ içine kopyalayıp -f ile verin."""
import os

from yolox_s_ti_lite import Exp as TiLiteExp


class Exp(TiLiteExp):
    def __init__(self):
        super().__init__()
        self.exp_name = os.path.splitext(os.path.basename(__file__))[0]
        self.num_classes = 4
        self.data_dir = "/content/dataset/sifir_atik"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.input_size = (640, 640)
        self.test_size = (640, 640)
        self.data_num_workers = 2
        self.max_epoch = 60
        self.warmup_epochs = 2
        self.no_aug_epochs = 8
        self.basic_lr_per_img = 0.005 / 64.0   # ince ayar: COCO eğitiminden düşük
        self.eval_interval = 5
        self.mosaic_prob = 1.0
