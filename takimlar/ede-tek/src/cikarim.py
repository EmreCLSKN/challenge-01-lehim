"""Kart üzerinde çıkarım: EfficientAD-S anomali modeli, TIDL hızlandırıcısı (C7x/MMA) + Arm CPU.

Ağın gövdesi (öğretmen, öğrenci, otokodlayıcı; 54 düğüm) derlenmiş TIDL alt grafiği olarak C7x'te,
son skor katmanları (haritaların birleştirilmesi, normalizasyon, 1x1 toplayıcı; 5 düğüm) onnxruntime'ın
CPU sağlayıcısıyla Arm'da çalışır. Bu ayrım derleme sırasında verilir (training/tidl_derle.py --cpu-katman)
ve model/tidl_8bit/ altındaki derlenmiş dosyalarda kayıtlıdır; burada ek bir ayar gerekmez.

Model klasöründe isteğe bağlı on_isleme.json varsa (kendi veri setimiz için):
  "yumusatma": küçültme öncesi Gauss yumuşatması (on_isleme.py; veri hazırlamadakiyle aynı olmalı)
  "yok_say":   56x56 .npy dosyası; 1 olan hücreler skora katılmaz (ör. sensör ızgaraları)
Dosya yoksa davranış öncekiyle aynıdır (VisA modelleri).

Yalnızca numpy, Pillow ve onnxruntime (Edge AI paketindeki TIDL sağlayıcılı sürüm) kullanır.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as rt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from on_isleme import kucult  # noqa: E402

BOYUT = 256
ORT = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def on_isle(goruntu):
    """PIL görüntüsü -> (1, 3, 256, 256) float32, ImageNet normalizasyonu (eğitimdekiyle aynı)."""
    x = np.asarray(goruntu.convert('RGB').resize((BOYUT, BOYUT)), np.float32) / 255.0
    return ((x - ORT) / STD).transpose(2, 0, 1)[None]


def haritayi_buyut(harita, boyut=BOYUT, dolgu=4):
    """56x56 haritayı EfficientAD'deki gibi 4 piksel sıfır dolgu + bilinear (align_corners=False) ile büyütür."""
    h = np.pad(np.asarray(harita, dtype=np.float32), dolgu)
    n = h.shape[0]
    k = np.clip((np.arange(boyut) + 0.5) * (n / boyut) - 0.5, 0, n - 1)
    k0 = np.floor(k).astype(int)
    k1 = np.minimum(k0 + 1, n - 1)
    w = (k - k0).astype(np.float32)
    satir = h[k0] * (1 - w)[:, None] + h[k1] * w[:, None]
    return satir[:, k0] * (1 - w)[None, :] + satir[:, k1] * w[None, :]


class AnomaliModeli:
    """model_dizini: model.onnx ve tidl_<bit>bit/ derlenmiş dosyalarını içeren klasör."""

    def __init__(self, model_dizini, bit=8, hizlandirici=True, bekleyen_is_parcacigi_donmesin=False):
        """bekleyen_is_parcacigi_donmesin: ORT'nin CPU iş parçacıkları iş beklerken çekirdeği meşgul etmesin
        (canlı demoda kamera, çizim ve model aynı anda çalıştığı için; değerlendirmede kapalı)."""
        model_dizini = Path(model_dizini)
        ayar = rt.SessionOptions()
        if bekleyen_is_parcacigi_donmesin:
            ayar.add_session_config_entry('session.intra_op.allow_spinning', '0')
        onnx_yolu = model_dizini / 'model.onnx'
        artifact = model_dizini / f'tidl_{bit}bit'
        self.hizlandirici = hizlandirici and 'TIDLExecutionProvider' in rt.get_available_providers()
        if hizlandirici and not self.hizlandirici:
            print('UYARI: TIDLExecutionProvider yok, model yalnız CPU ile çalışacak', file=sys.stderr)
        if self.hizlandirici:
            secenek = {'artifacts_folder': str(artifact), 'debug_level': 0}
            if os.environ.get('TIDL_TOOLS_PATH'):   # PC'deki TIDL öykünmesi; kartta gerekmez
                secenek['tidl_tools_path'] = os.environ['TIDL_TOOLS_PATH']
            self.oturum = rt.InferenceSession(str(onnx_yolu),
                                              providers=['TIDLExecutionProvider', 'CPUExecutionProvider'],
                                              provider_options=[secenek, {}], sess_options=ayar)
        else:
            self.oturum = rt.InferenceSession(str(onnx_yolu), providers=['CPUExecutionProvider'], sess_options=ayar)
        self.girdi_adi = self.oturum.get_inputs()[0].name
        ayar_yolu = model_dizini / 'on_isleme.json'
        ayar = json.loads(ayar_yolu.read_text()) if ayar_yolu.exists() else {}
        self.yumusatma = ayar.get('yumusatma')
        self.tut = None   # 56x56; 0 = yok sayılan hücre
        if ayar.get('yok_say'):
            self.tut = (np.load(model_dizini / ayar['yok_say']) == 0).astype(np.float32)

    def on_isle(self, goruntu):
        """Modelin ön işlemesi: on_isleme.json'daki yumuşatmayla küçültme + normalizasyon."""
        if self.yumusatma is not None:
            goruntu = kucult(goruntu, BOYUT, self.yumusatma)
        return on_isle(goruntu)

    def ham_harita(self, x):
        """(1, 3, 256, 256) girdi -> 56x56 anomali haritası (yok sayılan hücreler 0)."""
        h = self.oturum.run(None, {self.girdi_adi: x})[0][0, 0]
        return h if self.tut is None else h * self.tut

    def __call__(self, goruntu):
        """PIL görüntüsü -> (256x256 anomali haritası, görüntü skoru = haritanın en büyük değeri)."""
        harita = haritayi_buyut(self.ham_harita(self.on_isle(goruntu)))
        return harita, float(harita.max())
