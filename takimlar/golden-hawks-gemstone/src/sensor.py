"""IMX219 sensörünün pozlama süresi ve analog kazancını (ISO karşılığı) elle ayarlama.

Otomatik pozlamada ISP'nin 2A algoritması sensörü kendisi yönetir. Güneş altında (çatı, açık hava)
görüntü beyaza patlayıp mora dönerse elle ayara geçilir: ISP'ye sensör aygıtı verilmez, böylece
2A sensörün ayarını değiştiremez; değerler v4l2-ctl ile doğrudan sensöre yazılır.

Birimler (IMX219):
  exposure       satır cinsinden pozlama süresi. Güneşli dış ortam ~50-300, iç ortam ~1000-1700.
  analogue_gain  analog kazanç (ISO). En düşük değer en az gürültü; güneşte en düşükte bırakın.
"""
import re
import subprocess
import threading

AYARLAR = ("exposure", "analogue_gain", "digital_gain")


class SensorAyar:
    def __init__(self, subdev, manuel, pozlama=None, kazanc=None):
        self.subdev, self.manuel = subdev, manuel
        self.kilit = threading.Lock()
        self.aralik = self._aralik_oku()
        self.deger = {}
        if manuel:
            if pozlama is not None:
                self.deger["exposure"] = int(pozlama)
            if kazanc is not None:
                self.deger["analogue_gain"] = int(kazanc)
            elif "analogue_gain" in self.aralik:
                self.deger["analogue_gain"] = self.aralik["analogue_gain"]["min"]  # güneşte en düşük kazanç
            self._sinirla()

    def _aralik_oku(self):
        """v4l2-ctl --list-ctrls çıktısından her ayarın en düşük/en yüksek/şimdiki değerini okur."""
        try:
            cikti = subprocess.run(["v4l2-ctl", "-d", self.subdev, "--list-ctrls"],
                                   capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return {}
        aralik = {}
        for ad in AYARLAR:
            m = re.search(rf"^\s*{ad}\s.*?min=(-?\d+)\s+max=(-?\d+).*?value=(-?\d+)", cikti, re.M)
            if m:
                aralik[ad] = {"min": int(m[1]), "max": int(m[2]), "deger": int(m[3])}
        return aralik

    def _sinirla(self):
        for ad, v in list(self.deger.items()):
            if ad in self.aralik:
                self.deger[ad] = max(self.aralik[ad]["min"], min(self.aralik[ad]["max"], int(v)))

    def uygula(self, **ayarlar):
        """uygula(exposure=200, analogue_gain=0). Bilinmeyen ayarlar yok sayılır."""
        with self.kilit:
            for ad, v in ayarlar.items():
                if ad in AYARLAR and v is not None:
                    self.deger[ad] = int(v)
            self._sinirla()
        self.yaz()

    def yaz(self):
        with self.kilit:
            if not self.deger:
                return
            ayar = ",".join(f"{ad}={v}" for ad, v in self.deger.items())
        subprocess.run(["v4l2-ctl", "-d", self.subdev, f"--set-ctrl={ayar}"], capture_output=True, timeout=5)

    def surekli_yaz(self, dur, aralik_sn=0.5):
        """Kamera akışı başladıktan sonra da değerlerin sensörde kalması için arka planda tekrar yazar."""
        def _dongu():
            while not dur.wait(aralik_sn):
                self.yaz()
        threading.Thread(target=_dongu, daemon=True).start()

    def durum(self):
        with self.kilit:
            ayarlar = {ad: {**a, "deger": self.deger.get(ad, a["deger"])} for ad, a in self.aralik.items()}
        return {"manuel": self.manuel, "ayarlar": ayarlar}
