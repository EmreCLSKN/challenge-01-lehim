"""Kart üzerinde çıkarım katmanı (T3 Gemstone O1, TIDL hızlandırıcısı).

degerlendir.py ve kamera uygulaması yalnızca bu arayüzü bilir:
  yukle(goruntu_yolu) -> girdi          diskten okuma; süre ölçümüne GİRMEZ
  tespit_et(girdi)    -> (M, 6) dizi    [sinif, guven, x1, y1, x2, y2]; kutular 0-1 aralığında (görüntü
                                        genişlik/yüksekliğine bölünmüş). Ön ve son işleme süre ölçümüne
                                        GİRER: ölçülen gecikme uçtan uca değerdir.
  sinif numarası test-seti/siniflar.txt'deki sıradır (modelin kendi sırası değil; aşağıya bakın).

model/ klasörü (model/indir.txt ile HuggingFace'ten iner; kurulum.sh TIDL dosyalarını artifacts/ altına taşır):
  model/model.onnx            ham çıktılı ağ (P3/P4/P5; kutu çözümü ve NMS YOK, ağın tamamı hızlandırıcıda)
  model/model_bilgisi.json    giriş boyu ve renk sırası, sınıf adları, adımlar, reg_max
  model/artifacts/            TIDL derleme çıktısı
  model/derleme.json          derleme özeti (TIDL sürümü, bit, düğüm sayıları; kartta bilgi için)
Ön işleme: en boy oranı korunarak sabit giriş boyuna (640x384) sığdırılır (küçültmede INTER_AREA), sol üste
yapıştırılıp sağ/alt 114 ile doldurulur, 0-1 aralığı; teslimdeki YOLO11s için RGB (model_bilgisi.json "renk").
Kutu çözümü (DFL) ve NMS burada numpy ile yapılır (güven > 0.001, sınıf başına NMS IoU 0.7, en çok 300 kutu).
"Beyaz" adı geçen işlevler takımın bu yarışmadan önceki ağı için yazıldı; çıktı biçimi aynı olduğu için YOLO11s
paketinde de aynı kod kullanılır.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# ==== AYARLAR ====
BEYAZ_BILGI_DOSYASI = "model_bilgisi.json"
BEYAZ_DERLEME_DOSYASI = "derleme.json"
# Kutu çözümü burada yapıldığı için eşik de burada. 0.001 = Beyaz'ın doğrulama mAP'ını ölçtüğü eşik;
# daha yükseği PR eğrisini keser ve mAP'ı düşük gösterir. Canlı gösterimde (kamera.py) daha yüksek eşik verilir.
BEYAZ_OLCUM_GUVENI = 0.001
BEYAZ_NMS_IOU = 0.7
BEYAZ_EN_COK_TESPIT = 300
BEYAZ_EN_COK_ADAY = 30000                   # NMS öncesi üst sınır (yalnız aşırı durumda devreye girer)
NMS_BLOGU = 256                             # NMS adayları bu büyüklükte bloklarla işlenir (hız; sonuç değişmez)
SAGLAYICILAR = {
    "tidl": ["TIDLExecutionProvider", "CPUExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
}

try:  # Kartta OpenCV yoksa Pillow ile okunur (yeniden boyutlandırma sonuçları birebir aynı olmayabilir)
    import cv2
except ImportError:  # pragma: no cover - ortama bağlı
    cv2 = None


def goruntu_oku(goruntu_yolu: Path) -> np.ndarray:
    """Görüntüyü BGR sıralı uint8 (H, W, 3) dizi olarak okur."""
    if cv2 is not None:
        goruntu = cv2.imread(str(goruntu_yolu), cv2.IMREAD_COLOR)
        if goruntu is None:
            raise OSError(f"görüntü okunamadı: {goruntu_yolu}")
        return goruntu
    from PIL import Image
    with Image.open(goruntu_yolu) as resim:
        return np.asarray(resim.convert("RGB"))[:, :, ::-1].copy()


def sinif_adi_sadele(ad: str) -> str:
    """Sınıf adlarını karşılaştırmak için: Türkçe harfler ASCII'ye, büyük/küçük harf farkı yok.
    Böylece modeldeki 'Taşıt' ile test setindeki 'tasit' aynı sınıf sayılır."""
    return ad.strip().translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")).casefold()


def oturum_ac(model_yolu: Path, artifacts_klasoru: Path, saglayici: str):
    """ONNX Runtime oturumu. 'tidl' istenip sağlayıcı yoksa HATA verir: sessizce CPU'ya düşmek,
    hızlandırıcıyla ölçülmüş gibi görünen yanlış bir sonuç üretir."""
    import onnxruntime as ort  # kartta Edge AI paketiyle gelir; bilgisayarda TI'ın onnxruntime-tidl'i

    if saglayici not in SAGLAYICILAR:
        raise ValueError(f"saglayici 'tidl' ya da 'cpu' olmalı, verilen: {saglayici}")
    mevcut = ort.get_available_providers()
    if saglayici == "tidl" and "TIDLExecutionProvider" not in mevcut:
        raise RuntimeError(
            f"TIDLExecutionProvider yok (mevcut: {mevcut}). Kartta 'sudo su' + 'source /opt/t3-edgeai-env' "
            "yapıldı mı, /boot/uEnv.txt'de Edge AI overlay'i var mı? Yalnız CPU ile ölçmek için --saglayici cpu.")
    oturum_ayarlari = ort.SessionOptions()
    oturum_ayarlari.log_severity_level = 3
    saglayici_ayarlari = [{}]
    if saglayici == "tidl":
        if not artifacts_klasoru.is_dir():
            raise FileNotFoundError(f"{artifacts_klasoru} yok: model hızlandırıcıya derlenmemiş")
        tidl_ayarlari = {"artifacts_folder": str(artifacts_klasoru), "debug_level": 0}
        if os.environ.get("TIDL_TOOLS_PATH"):  # yalnızca bilgisayardaki benzetimde gerekir
            tidl_ayarlari["tidl_tools_path"] = os.environ["TIDL_TOOLS_PATH"]
        saglayici_ayarlari = [tidl_ayarlari, {}]
    return ort.InferenceSession(str(model_yolu), providers=SAGLAYICILAR[saglayici],
                                provider_options=saglayici_ayarlari, sess_options=oturum_ayarlari)


class Tespitci:
    """Ortak arayüz: yukle() diskten okur (süreye girmez), tespit_et() uçtan uca tespit (süreye girer)."""

    def yukle(self, goruntu_yolu: Path) -> np.ndarray:
        return goruntu_oku(goruntu_yolu)

    def tespit_et(self, girdi: np.ndarray) -> np.ndarray:
        raise NotImplementedError


# ---------------------------------------------------------------------------------------------------
# Beyaz paketi
# ---------------------------------------------------------------------------------------------------

def beyaz_boyutlandir(goruntu: np.ndarray, genislik: int, yukseklik: int, dolgu: int,
                      tuval: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Beyaz eğitimindeki yerleşim: oran korunarak sığdır, sol üste koy, sağ/alt dolgu. (tuval, oran) döndürür.
    Küçültmede INTER_AREA (Beyaz'ın resize'ı ile aynı; INTER_LINEAR daha hızlı ama farklı piksel üretir ve modelin
    doğruluğu o girdiyle ölçülmedi). tuval verilirse her karede yeniden bellek ayrılmaz (kartta her ayırma pahalı)."""
    oran = min(genislik / goruntu.shape[1], yukseklik / goruntu.shape[0])
    yeni_g = max(1, int(round(goruntu.shape[1] * oran)))
    yeni_y = max(1, int(round(goruntu.shape[0] * oran)))
    if tuval is None:
        tuval = np.empty((yukseklik, genislik, 3), dtype=np.uint8)
    if (yeni_g, yeni_y) == goruntu.shape[1::-1]:
        tuval[:yeni_y, :yeni_g] = goruntu
    elif cv2 is not None:
        yontem = cv2.INTER_AREA if yeni_g < goruntu.shape[1] else cv2.INTER_LINEAR
        if yeni_g == genislik:  # tam genişlik: satırlar bitişik, OpenCV doğrudan tuvale yazar (ara kopya yok)
            cv2.resize(goruntu, (yeni_g, yeni_y), dst=tuval[:yeni_y], interpolation=yontem)
        else:
            tuval[:yeni_y, :yeni_g] = cv2.resize(goruntu, (yeni_g, yeni_y), interpolation=yontem)
    else:  # pragma: no cover - ortama bağlı
        from PIL import Image
        tuval[:yeni_y, :yeni_g] = np.asarray(Image.fromarray(goruntu).resize((yeni_g, yeni_y), Image.BILINEAR))
    tuval[yeni_y:] = dolgu          # yalnız dolgu bölgesi yazılır (önceki kareden kalan görüntü silinsin)
    tuval[:yeni_y, yeni_g:] = dolgu
    return tuval, oran


def nms(kutular: np.ndarray, guvenler: np.ndarray, iou_esigi: float, en_cok: int, blok: int = NMS_BLOGU) -> np.ndarray:
    """Açgözlü NMS: en güvenli kutuyu al, onunla IoU'su eşiği aşanları at. Seçilen indisler (güven sırasıyla).

    Klasik yazımda her tutulan kutu KALAN BÜTÜN adaylarla karşılaştırılır: kalabalık sahnede (0,001 eşiğinde binlerce
    aday) bu, kartın CPU'sunda ağın kendisi kadar sürer. Burada adaylar güven sırasıyla bloklara bölünür:
      1) bloğun adayları önce önceki bloklarda tutulan kutularla (en çok 300) tek matris işlemiyle elenir,
      2) blok içinde kalanlar sırayla dolaşılır; her tutulan kutu yalnız kendi bloğunun geri kalanıyla karşılaştırılır.
    Bir aday ancak kendisinden güvenli bir tutulan kutuyla IoU > eşik ise atılır; bu koşul iki yazımda da aynıdır ve
    IoU her çift için aynı işlem sırasıyla hesaplanır: sonuç klasik yazımla BİREBİR aynıdır (test_cikarim.py sınar)."""
    sira = np.argsort(-guvenler, kind="stable")
    sirali = kutular[sira]
    sol, ust, sag, alt = (np.ascontiguousarray(sirali[:, kolon]) for kolon in range(4))
    alanlar = np.maximum(sag - sol, 0) * np.maximum(alt - ust, 0)
    tutulan: list[int] = []

    def iou_hesapla(birinci, ikinci):
        """birinci ve ikinci konum dizileri (yayınlanabilir şekillerde) arasındaki IoU."""
        kesisim = (np.maximum(np.minimum(sag[birinci], sag[ikinci]) - np.maximum(sol[birinci], sol[ikinci]), 0)
                   * np.maximum(np.minimum(alt[birinci], alt[ikinci]) - np.maximum(ust[birinci], ust[ikinci]), 0))
        return kesisim / (alanlar[birinci] + alanlar[ikinci] - kesisim + 1e-9)

    for blok_basi in range(0, len(sira), blok):
        blok_sonu = min(blok_basi + blok, len(sira))
        canli = np.ones(blok_sonu - blok_basi, dtype=bool)
        if tutulan:  # 1) önceki bloklarda tutulanlarla eleme: (tutulan, blok) matrisi
            canli &= (iou_hesapla(np.asarray(tutulan)[:, None], np.arange(blok_basi, blok_sonu)[None, :])
                      <= iou_esigi).all(0)
        konum = 0
        while True:  # 2) blok içi: döngü yalnız TUTULAN kutu sayısı kadar döner (atılanlar argmax ile atlanır)
            bakilacak = canli[konum:]
            if not bakilacak.any():
                break
            secilen = konum + int(bakilacak.argmax())
            tutulan.append(blok_basi + secilen)
            if len(tutulan) >= en_cok:
                return sira[np.asarray(tutulan, dtype=np.int64)]
            geri_kalan = np.arange(blok_basi + secilen + 1, blok_sonu)
            canli[secilen + 1:] &= iou_hesapla(blok_basi + secilen, geri_kalan) <= iou_esigi
            konum = secilen + 1
    return sira[np.asarray(tutulan, dtype=np.int64)]


class BeyazTespitci(Tespitci):
    """Ham kafalı tespit paketi (Beyaz Studio ya da training/yolo_disa_aktar.py ile Ultralytics YOLO11): ağ ham
    ölçek çıktıları (DFL kutu dağılımı + sınıf logit'leri) verir, kutu çözümü ve NMS burada yapılır."""

    rgb = False  # model_bilgisi.json "renk": "RGB" ise True (Ultralytics); Beyaz paketleri BGR
    nms_iou = BEYAZ_NMS_IOU  # ölçüm değeri; canlı gösterim (kamera.py) daha sıkısını verir

    def __init__(self, model_dizini: Path, sinif_adlari: list[str] | None, saglayici: str = "tidl",
                 guven_esigi: float = BEYAZ_OLCUM_GUVENI, sinif_bagimsiz_nms: bool = False):
        model_dizini = Path(model_dizini).resolve()
        self.bilgi = json.loads((model_dizini / BEYAZ_BILGI_DOSYASI).read_text(encoding="utf-8"))
        derleme_yolu = model_dizini / BEYAZ_DERLEME_DOSYASI
        # paket_sina.py derleme bilgisini 'ayarlar["derleme"]'den okur
        self.ayarlar = {"derleme": json.loads(derleme_yolu.read_text(encoding="utf-8")) if derleme_yolu.is_file() else {}}
        girdi = self.bilgi["girdi"]
        if girdi.get("renk", "BGR") not in ("BGR", "RGB") or girdi.get("aralik", "0-1") != "0-1":
            raise ValueError(f"beklenmeyen giriş biçimi: {girdi} (renk BGR ya da RGB, aralık 0-1 olmalı)")
        # Beyaz paketleri BGR, Ultralytics (YOLO11) paketleri RGB bekler (training/yolo_disa_aktar.py)
        self.rgb = girdi.get("renk", "BGR") == "RGB"
        self.genislik, self.yukseklik, self.dolgu = int(girdi["genislik"]), int(girdi["yukseklik"]), int(girdi["dolgu"])
        self.giris_adi = girdi["ad"]
        self.cikis_adlari = list(self.bilgi["ciktilar"])
        self.adimlar = [float(adim) for adim in self.bilgi["adimlar"]]
        self.reg_max = int(self.bilgi["reg_max"])
        self.model_siniflari = list(self.bilgi["siniflar"])
        self.guven_esigi = float(guven_esigi)
        self.sinif_bagimsiz_nms = sinif_bagimsiz_nms
        self.sinif_eslesmesi, self.atilan_siniflar = self.siniflari_eslestir(sinif_adlari)
        self.sinif_sayisi = int(self.sinif_eslesmesi.max()) + 1
        self.izgara = self.izgara_hazirla()
        # Her karede yeniden ayrılmayan ara bellekler (kartın CPU'sunda bellek ayırma ve sıfırlama ölçülür derecede pahalı)
        self.tuval = np.empty((self.yukseklik, self.genislik, 3), dtype=np.uint8)
        self.tensor = np.empty((1, 3, self.yukseklik, self.genislik), dtype=np.float32)
        self.oturum = oturum_ac(model_dizini / "model.onnx", model_dizini / "artifacts", saglayici)
        self.saglayici = saglayici

    def siniflari_eslestir(self, sinif_adlari: list[str] | None) -> tuple[np.ndarray, list[str]]:
        """Model sınıfı i -> test seti sınıf numarası (yoksa -1). Model test setinde olmayan bir sınıfı da
        biliyorsa (ör. 'İnsan') o tespitler atılır; test setindeki bir sınıfı modelde bulamazsa HATA:
        o sınıfın AP'si sessizce 0 çıkacaktı."""
        if sinif_adlari is None:  # sınıf listesi verilmedi (ör. paket_sina.py): modelin kendi sırası
            return np.arange(len(self.model_siniflari), dtype=np.int64), []
        test_sirasi = {sinif_adi_sadele(ad): sira for sira, ad in enumerate(sinif_adlari)}
        eslesme = np.array([test_sirasi.get(sinif_adi_sadele(ad), -1) for ad in self.model_siniflari], dtype=np.int64)
        eksik = [ad for ad in sinif_adlari if sinif_adi_sadele(ad) not in {sinif_adi_sadele(m) for m in self.model_siniflari}]
        if eksik:
            raise ValueError(f"siniflar.txt'deki {eksik} modelde yok (model sınıfları: {self.model_siniflari}). "
                             "Ad yazımı farklı olabilir: Türkçe harf ve büyük/küçük harf farkı önemsenmez, başka fark önemlidir.")
        atilan = [ad for ad, sira in zip(self.model_siniflari, eslesme) if sira < 0]
        if atilan:
            print(f"[bilgi] modelin {atilan} sınıf(lar)ı test setinde yok; bu tespitler atılıyor.", file=sys.stderr)
        return eslesme, atilan

    def izgara_hazirla(self) -> tuple[np.ndarray, np.ndarray]:
        """Her çıkış hücresinin merkezi ((ızgara+0.5)*adım) ve adımı. Giriş boyu sabit olduğundan bir kez hesaplanır."""
        merkezler, adimlar = [], []
        for adim in self.adimlar:
            hucre_y, hucre_x = int(np.ceil(self.yukseklik / adim)), int(np.ceil(self.genislik / adim))
            izgara_x, izgara_y = np.meshgrid((np.arange(hucre_x, dtype=np.float32) + 0.5) * adim,
                                             (np.arange(hucre_y, dtype=np.float32) + 0.5) * adim)
            merkezler.append(np.stack([izgara_x.ravel(), izgara_y.ravel()], -1))
            adimlar.append(np.full((hucre_y * hucre_x, 1), adim, np.float32))
        return np.concatenate(merkezler), np.concatenate(adimlar)

    def on_isle(self, goruntu_bgr: np.ndarray) -> tuple[np.ndarray, float, float]:
        tuval, oran = beyaz_boyutlandir(goruntu_bgr, self.genislik, self.yukseklik, self.dolgu, self.tuval)
        # HWC uint8 -> CHW float32 /255 tek geçişte, hazır belleğe. dtype açıkça float32: numpy 1.x'te uint8 / float32
        # sayı kuralı daha düşük duyarlılık seçebiliyor. Değerler astype(float32) / 255 ile bit bit aynı.
        kanallar = tuval[:, :, ::-1] if self.rgb else tuval  # görüntü BGR okunur; RGB modelde kanallar ters çevrilir
        np.divide(kanallar.transpose(2, 0, 1), np.float32(255.0), out=self.tensor[0], dtype=np.float32)
        return self.tensor, oran, oran

    def kutulari_coz(self, ciktilar) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ham çıktılar -> (xyxy kutular giriş pikselinde, güven, model sınıfı). Beyaz'ın decode_boxes'ının
        numpy hâli: her kenar için reg_max kutucuklu olasılığın beklenen değeri = hücre merkezinden uzaklık."""
        sinif_sayisi = len(self.model_siniflari)
        duz = []
        for cikti in ciktilar:
            cikti = np.asarray(cikti, dtype=np.float32)
            if cikti.shape[1] != 4 * self.reg_max + sinif_sayisi:
                raise ValueError(f"çıkış kanal sayısı {cikti.shape[1]}, beklenen {4 * self.reg_max + sinif_sayisi}: "
                                 "model_bilgisi.json bu modele ait mi?")
            duz.append(cikti[0].reshape(cikti.shape[1], -1).T)
        duz = np.concatenate(duz)
        merkezler, adimlar = self.izgara
        if len(duz) != len(merkezler):
            raise ValueError(f"çıkış hücre sayısı {len(duz)}, beklenen {len(merkezler)} (giriş boyu uyuşmuyor)")
        sinif_logit = duz[:, 4 * self.reg_max:]
        siniflar = sinif_logit.argmax(1)
        # Sigmoid yalnız en büyük logit'e: binlerce hücrenin hepsine üstel almamak için (kartın CPU'su yavaş)
        # Çok negatif logit'te exp taşar (inf) ve güven doğru biçimde 0 olur; uyarı bastırılır
        with np.errstate(over="ignore"):
            guvenler = 1.0 / (1.0 + np.exp(-sinif_logit[np.arange(len(duz)), siniflar]))
        secilen = guvenler > self.guven_esigi
        # Test setinde olmayan sınıfın tespiti hiç çözülmez (sınıf başına NMS'de sonucu değiştirmez)
        secilen &= self.sinif_eslesmesi[siniflar] >= 0
        if not secilen.any():
            return np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        dagilim = duz[secilen, :4 * self.reg_max].reshape(-1, 4, self.reg_max)
        dagilim = np.exp(dagilim - dagilim.max(-1, keepdims=True))
        dagilim /= dagilim.sum(-1, keepdims=True)
        uzaklik = (dagilim @ np.arange(self.reg_max, dtype=np.float32)) * adimlar[secilen]
        merkez = merkezler[secilen]
        kutular = np.concatenate([merkez - uzaklik[:, :2], merkez + uzaklik[:, 2:]], 1)
        return kutular, guvenler[secilen].astype(np.float32), siniflar[secilen]

    def tespit_et(self, girdi: np.ndarray) -> np.ndarray:
        yukseklik, genislik = girdi.shape[:2]
        tensor, oran, _ = self.on_isle(girdi)
        ciktilar = self.oturum.run(self.cikis_adlari, {self.giris_adi: tensor})
        kutular, guvenler, siniflar = self.kutulari_coz(ciktilar)
        if len(guvenler) > BEYAZ_EN_COK_ADAY:
            ust = np.argsort(-guvenler, kind="stable")[:BEYAZ_EN_COK_ADAY]
            kutular, guvenler, siniflar = kutular[ust], guvenler[ust], siniflar[ust]
        # Sınıf başına NMS: her sınıfın kutuları ayrı bir bölgeye kaydırılır, sınıflar birbirini bastıramaz
        # (torchvision batched_nms ile aynı yöntem; Beyaz'ın ölçümü bunu kullanır).
        kaydirma = 0.0 if self.sinif_bagimsiz_nms else siniflar.astype(np.float32)[:, None] * (float(kutular.max(initial=0)) + 1.0)
        kalan = nms(kutular + kaydirma, guvenler, self.nms_iou, BEYAZ_EN_COK_TESPIT)
        kutular, guvenler, siniflar = kutular[kalan].astype(np.float64) / oran, guvenler[kalan], siniflar[kalan]
        # np.clip yerine minimum/maksimum: aynı değerler, numpy'ın clip sarmalayıcısı küçük dizilerde belirgin yavaş
        x1 = np.minimum(np.maximum(kutular[:, 0], 0), genislik) / genislik
        y1 = np.minimum(np.maximum(kutular[:, 1], 0), yukseklik) / yukseklik
        x2 = np.minimum(np.maximum(kutular[:, 2], 0), genislik) / genislik
        y2 = np.minimum(np.maximum(kutular[:, 3], 0), yukseklik) / yukseklik
        test_sinifi = self.sinif_eslesmesi[siniflar].astype(np.float64)
        return np.stack([test_sinifi, guvenler.astype(np.float64), x1, y1, x2, y2], axis=1).reshape(-1, 6)


def tespitci_olustur(model_dizini: Path, sinif_adlari: list[str] | None, saglayici: str = "tidl",
                     guven_esigi: float | None = None) -> BeyazTespitci:
    """sinif_adlari: test-seti/siniflar.txt sırası (None = modelin kendi sırası).
    guven_esigi: None = ölçüm eşiği (0.001). Canlı gösterimde yükseltilir ki çizilmeyecek kutuların
    çözümüne zaman harcanmasın."""
    if not (Path(model_dizini) / BEYAZ_BILGI_DOSYASI).is_file():
        raise FileNotFoundError(f"{Path(model_dizini) / BEYAZ_BILGI_DOSYASI} yok: model paketi alınmamış "
                                "(indirme adımları: model/README.md)")
    return BeyazTespitci(model_dizini, sinif_adlari, saglayici,
                         BEYAZ_OLCUM_GUVENI if guven_esigi is None else guven_esigi)
