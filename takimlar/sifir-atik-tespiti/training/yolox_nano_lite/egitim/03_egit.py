"""Egitim + GPU korumasi. Kullanim: 03_egit.py <config> <cikti> [--resume] [--kisa N] [--yigin B]
GPU korumasi: sicaklik SICAK'a ulasinca egitim SOGUK'a inene kadar duraklar; KRITIK'te kayit alinip cikilir."""
import argparse, csv, os, subprocess, threading, time, torch
from mmengine.config import Config
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmdet.utils import register_all_modules, get_replacement_dict
from edgeai_torchmodelopt import xmodelopt
SICAK, SOGUK, KRITIK = 83, 74, 92
a = argparse.ArgumentParser(); a.add_argument('config'); a.add_argument('cikti'); a.add_argument('--resume', action='store_true'); a.add_argument('--kisa', type=int); a.add_argument('--yigin', type=int); a = a.parse_args()
def gpu():
    r = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu,memory.used,utilization.gpu,clocks.sm,clocks_throttle_reasons.active', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout
    v = [x.strip() for x in r.split(',')]; return int(v[0]), int(v[1]), v[2], v[3], v[4]
class GPUKoruma(Hook):
    priority = 'VERY_HIGH'
    def before_train(self, runner):
        self.t = None; self.dur = False; self.say = 0; self.maks = 0; self.f = open(os.path.join(a.cikti, 'gpu.csv'), 'a', newline='')
        threading.Thread(target=self.izle, daemon=True).start()
    def izle(self):
        hata = 0
        while not self.dur:
            try: v = gpu(); self.t = v[0]; self.maks = max(self.maks, v[0]); csv.writer(self.f).writerow([time.strftime('%F %T'), *v]); self.f.flush(); hata = 0
            except Exception: hata += 1; self.t = SICAK if hata > 5 else self.t       # sicaklik okunamiyorsa guvenli tarafta kal
            time.sleep(3)
    def before_train_iter(self, runner, batch_idx, data_batch=None):
        if self.t is None or self.t < SICAK: return
        self.say += 1; s = time.time(); runner.logger.warning(f'GPU {self.t}C: sogumak icin duraklatildi')
        while self.t > SOGUK:
            if self.t >= KRITIK and time.time() - s > 30: raise RuntimeError(f'GPU {self.t}C: guvenlik icin durduruldu (kayittan --resume ile surdurulebilir)')
            if time.time() - s > 900: raise RuntimeError('GPU 15 dakikada sogumadi')
            time.sleep(2)
        runner.logger.warning(f'devam: {self.t}C, {time.time()-s:.0f}s beklendi')
    def after_train_epoch(self, runner): runner.logger.info(f'GPU simdi {self.t}C, en yuksek {self.maks}C, duraklama {self.say}, VRAM tepe {torch.cuda.max_memory_allocated()/1e9:.2f} GB')
    def after_train(self, runner): self.dur = True
register_all_modules(); cfg = Config.fromfile(a.config); cfg.work_dir = a.cikti; os.makedirs(a.cikti, exist_ok=True)
if a.yigin: cfg.train_dataloader.batch_size = a.yigin; cfg.optim_wrapper.optimizer.lr = 0.01 * a.yigin / 64
if a.kisa: cfg.train_cfg.max_epochs = a.kisa; cfg.train_cfg.val_interval = 1; cfg.train_cfg.pop('dynamic_intervals'); cfg.custom_hooks[0].num_last_epochs = 1; cfg.param_scheduler = [dict(type='LinearLR', start_factor=0.1, by_epoch=False, begin=0, end=100)]
son = os.path.join(a.cikti, 'last_checkpoint'); cfg.resume = bool(a.resume and os.path.exists(son))
if cfg.resume: cfg.load_from = None
r = Runner.from_cfg(cfg); d = next(r.model.parameters()).device
r.model = xmodelopt.surgery.v1.convert_to_lite_model(r.model, replacement_dict=get_replacement_dict(1, cfg)).to(d)
r.register_hook(GPUKoruma()); r.train(); print('EGITIM BITTI', flush=True)
