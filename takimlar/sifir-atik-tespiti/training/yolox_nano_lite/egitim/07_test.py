"""PyTorch modelini MMDetection'in resmi COCO olcumuyle sinar. Kullanim: 07_test.py <config> <agirlik> <bolme.json> [skor_esigi] [nms_iou]"""
import sys, tempfile
from mmengine.config import Config
from mmengine.runner import Runner, load_checkpoint
from mmdet.utils import register_all_modules, get_replacement_dict
from edgeai_torchmodelopt import xmodelopt
register_all_modules(); c = Config.fromfile(sys.argv[1]); c.work_dir = tempfile.mkdtemp(); c.load_from = None
c.test_dataloader.dataset.ann_file = sys.argv[3]; c.test_evaluator.ann_file = c.VERI + sys.argv[3]
if len(sys.argv) > 4: c.model.test_cfg.score_thr = float(sys.argv[4]); c.model.test_cfg.nms.iou_threshold = float(sys.argv[5])
c.custom_hooks = []; r = Runner.from_cfg(c); d = next(r.model.parameters()).device
r.model = xmodelopt.surgery.v1.convert_to_lite_model(r.model, replacement_dict=get_replacement_dict(1, c)).to(d); load_checkpoint(r.model, sys.argv[2], map_location='cpu', strict=True)
m = r.test(); print('SONUC', sys.argv[3], {k.split('/')[-1]: round(float(v), 4) for k, v in m.items()})
