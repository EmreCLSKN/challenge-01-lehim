"""EfficientAD-S eğitimi (öğrenci + otokodlayıcı; öğretmen ön-eğitimli ve dondurulmuş).

Eğitim döngüsü EfficientAD'nin açık kaynak uyarlamasını izler
(https://github.com/nelson1425/EfficientAD, Apache-2.0). ImageNet cezası bu sürümde kapalıdır.

Kullanım:
  python egit.py --veri ~/t3/data/hazir/pcb1 --ogretmen ~/t3/EfficientAD/models/teacher_small.pth \
                 --cikti ~/t3/ciktilar/pcb1 --adim 70000
Çıktı: <cikti>/paket.pt  (ağırlıklar + normalizasyon istatistikleri) ve metrikler.json
"""
import argparse
import itertools
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import ortak
from metrik import degerlendir

TOHUM = 42


class Klasor(Dataset):
    def __init__(self, klasor, donusum):
        self.yollar = sorted(Path(klasor).glob('*.png'))
        self.donusum = donusum

    def __len__(self):
        return len(self.yollar)

    def __getitem__(self, i):
        return self.donusum(Image.open(self.yollar[i]).convert('RGB'))


def sonsuz(loader):
    while True:
        yield from loader


@torch.no_grad()
def ogretmen_istatistik(ogretmen, loader, cihaz):
    ortlar = [ogretmen(x.to(cihaz)).mean(dim=[0, 2, 3]) for x in tqdm(loader, desc='öğretmen ort.')]
    ort = torch.stack(ortlar).mean(0)[None, :, None, None]
    var = [((ogretmen(x.to(cihaz)) - ort) ** 2).mean(dim=[0, 2, 3]) for x in tqdm(loader, desc='öğretmen std')]
    std = torch.stack(var).mean(0).sqrt()[None, :, None, None]
    return ort, std


@torch.no_grad()
def harita_normalizasyonu(modeller, loader, cihaz):
    st, ae = [], []
    for x in loader:
        _, m_st, m_ae = ortak.tahmin(x.to(cihaz), *modeller)
        st.append(m_st)
        ae.append(m_ae)
    st, ae = torch.cat(st), torch.cat(ae)
    return [torch.quantile(st, 0.9).item(), torch.quantile(st, 0.995).item(),
            torch.quantile(ae, 0.9).item(), torch.quantile(ae, 0.995).item()]


@torch.no_grad()
def test_et(modeller, q, test_klasoru, cihaz):
    yollar = sorted((Path(test_klasoru) / 'goruntuler').glob('*.png'))
    haritalar, maskeler = [], []
    for y in yollar:
        x = ortak.temel_donusum(Image.open(y).convert('RGB'))[None].to(cihaz)
        h, _, _ = ortak.tahmin(x, *modeller, q=q)
        haritalar.append(ortak.haritayi_buyut(h)[0, 0].cpu().numpy())
        maskeler.append(np.array(Image.open(Path(test_klasoru) / 'maskeler' / y.name)))
    return degerlendir(np.stack(haritalar), np.stack(maskeler))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--veri', required=True, type=Path)
    p.add_argument('--ogretmen', required=True, type=Path)
    p.add_argument('--cikti', required=True, type=Path)
    p.add_argument('--adim', type=int, default=70000)
    p.add_argument('--ae', default='ozgun', choices=sorted(ortak.AE_TURLERI),
                   help='otokodlayıcı: ozgun (EfficientAD) ya da tidl (tamamı C7x uyumlu)')
    p.add_argument('--artirma', action='store_true',
                   help='eğitimde küçük kayma/dönme/ölçek artırması (elle yerleştirilen kartlar için)')
    a = p.parse_args()

    torch.manual_seed(TOHUM)
    np.random.seed(TOHUM)
    random.seed(TOHUM)
    cihaz = 'cuda' if torch.cuda.is_available() else 'cpu'
    a.cikti.mkdir(parents=True, exist_ok=True)

    donusum = ortak.egitim_donusumu_artirmali if a.artirma else ortak.egitim_donusumu
    egitim = DataLoader(Klasor(a.veri / 'egitim', donusum), batch_size=1,
                        shuffle=True, num_workers=4, pin_memory=True)
    egitim_sade = DataLoader(Klasor(a.veri / 'egitim', ortak.temel_donusum), batch_size=1)
    dogrulama = DataLoader(Klasor(a.veri / 'dogrulama', ortak.temel_donusum), batch_size=1)

    ogretmen = ortak.pdn_small(ortak.KANAL)
    ogretmen.load_state_dict(torch.load(a.ogretmen, map_location='cpu'))
    ogrenci = ortak.pdn_small(2 * ortak.KANAL)
    ae = ortak.AE_TURLERI[a.ae](ortak.KANAL)
    ogretmen.eval().to(cihaz)
    ogrenci.train().to(cihaz)
    ae.train().to(cihaz)

    ogr_ort, ogr_std = ogretmen_istatistik(ogretmen, egitim_sade, cihaz)

    opt = torch.optim.Adam(itertools.chain(ogrenci.parameters(), ae.parameters()),
                           lr=1e-4, weight_decay=1e-5)
    plan = torch.optim.lr_scheduler.StepLR(opt, step_size=int(0.95 * a.adim), gamma=0.1)

    t0 = time.time()
    ilerleme = tqdm(range(a.adim))
    for i, (x_st, x_ae) in zip(ilerleme, sonsuz(egitim)):
        x_st, x_ae = x_st.to(cihaz), x_ae.to(cihaz)
        with torch.no_grad():
            t_st = (ogretmen(x_st) - ogr_ort) / ogr_std
            t_ae = (ogretmen(x_ae) - ogr_ort) / ogr_std
        s_st = ogrenci(x_st)[:, :ortak.KANAL]
        d_st = (t_st - s_st) ** 2
        d_sert = torch.quantile(d_st, q=0.999)
        kayip_st = d_st[d_st >= d_sert].mean()

        a_cik = ae(x_ae)
        s_ae = ogrenci(x_ae)[:, ortak.KANAL:]
        kayip = kayip_st + ((t_ae - a_cik) ** 2).mean() + ((a_cik - s_ae) ** 2).mean()

        opt.zero_grad()
        kayip.backward()
        opt.step()
        plan.step()
        if i % 50 == 0:
            ilerleme.set_description(f'kayıp {kayip.item():.4f}')

    ogrenci.eval()
    ae.eval()
    modeller = (ogretmen, ogrenci, ae, ogr_ort, ogr_std)
    q = harita_normalizasyonu(modeller, dogrulama, cihaz)
    sonuc = test_et(modeller, q, a.veri / 'test', cihaz)
    sonuc.update(adim=a.adim, ae=a.ae, artirma=a.artirma, egitim_suresi_dk=round((time.time() - t0) / 60, 1),
                 n_egitim=len(egitim.dataset))
    print(json.dumps(sonuc, indent=2, ensure_ascii=False))

    torch.save({'ogretmen': ogretmen.state_dict(), 'ogrenci': ogrenci.state_dict(),
                'ae': ae.state_dict(), 'ogr_ort': ogr_ort.cpu(), 'ogr_std': ogr_std.cpu(),
                'q': q, 'ae_tur': a.ae}, a.cikti / 'paket.pt')
    (a.cikti / 'metrikler_fp32.json').write_text(json.dumps(sonuc, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
