"""model/model.onnx sözleşme kontrolü (G-26 çıktısı, G-32 girdisi).

Model main'e girmeden önce, değerlendirme ve canlı demonun beklediği biçime uyup uymadığını
tek komutla denetler:

  model_dosyasi     model var ve onnxruntime ile açılıyor
  opset             varsayılan alan opset'i 13 (onnx kuruluysa)
  softmax_dugumu    çıkışı Softmax/LogSoftmax/Sigmoid üretmiyor: ham logit (onnx kuruluysa)
  giris_boyutu      tek giriş, float32, (1, 3, 224, 224) (önişleme bunu üretir)
  cikti_boyutu      logit sayısı siniflar.txt'deki sınıf sayısına eşit
  sonlu_deger       logitlerde NaN/inf yok
  softmaxsiz_cikti  çıktılar olasılık gibi görünmüyor (satır toplamı 1 değil)
  sinif_sirasi      örnek görüntülerde model çıkış sırası siniflar.txt ile uyumlu
  sicaklik, esik    model/esik.json geçerli

Çalıştırma (takım klasöründen):
  python3 src/model_kontrol.py                 # model/model.onnx, test-seti/, model/esik.json
  python3 src/model_kontrol.py --model yeni.onnx --ornek 10

Herhangi bir HATA varsa çıkış kodu 1'dir. Komut satırı yolları çalışma dizini içinde olmalıdır.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import karar  # noqa: E402
import onisleme  # noqa: E402

TAMAM, UYARI, HATA, ATLANDI = "TAMAM", "UYARI", "HATA", "ATLANDI"
BEKLENEN_OPSET = 13
OLASILIK_DUGUMLERI = {"Softmax", "LogSoftmax", "Sigmoid"}
GECIRGEN_DUGUMLER = {"Identity", "Reshape", "Flatten", "Squeeze", "Unsqueeze"}
EN_FAZLA_SIRA_SINIFI = 8  # sınıf sırası denetimi tüm permütasyonları dener (8! = 40320)


class Bulgu(NamedTuple):
    seviye: str
    kontrol: str
    mesaj: str


def guvenli_yol(yol: Path | str, kok: Path) -> Path:
    """CLI yolunu kök içinde kanonikleştirir; kök dışına çıkan yolu reddeder (path traversal)."""
    taban = os.path.realpath(str(kok))
    aday = os.path.realpath(os.path.join(taban, str(yol)))
    if aday != taban and not aday.startswith(taban + os.sep):
        raise ValueError(f"Güvenlik: çalışma dizini dışındaki yola erişim reddedildi: {yol}")
    return Path(aday)


def cikis_kodu(bulgular: list[Bulgu]) -> int:
    return 1 if any(b.seviye == HATA for b in bulgular) else 0


def cikti_denetle(logitler: np.ndarray, sinif_sayisi: int) -> list[Bulgu]:
    """logitler: (örnek, çıkış) dizisi."""
    logitler = np.asarray(logitler, dtype=np.float64)
    if logitler.shape[-1] != sinif_sayisi:
        return [Bulgu(HATA, "cikti_boyutu",
                      f"model {logitler.shape[-1]} değer veriyor, siniflar.txt'de {sinif_sayisi} sınıf var")]
    bulgular = [Bulgu(TAMAM, "cikti_boyutu", f"{sinif_sayisi} logit")]
    if not np.all(np.isfinite(logitler)):
        bulgular.append(Bulgu(HATA, "sonlu_deger", "logitlerde NaN ya da sonsuz değer var"))
        return bulgular
    bulgular.append(Bulgu(TAMAM, "sonlu_deger", "tüm logitler sonlu"))
    olasilik_gibi = (logitler.min() >= 0.0 and logitler.max() <= 1.0
                     and np.allclose(logitler.sum(axis=-1), 1.0, atol=1e-3))
    if olasilik_gibi:
        bulgular.append(Bulgu(HATA, "softmaxsiz_cikti",
                              "çıktılar olasılık gibi (0-1 arası, toplamı 1): Softmax'ı kaldırıp ham logit verin"))
    else:
        bulgular.append(Bulgu(TAMAM, "softmaxsiz_cikti", "çıktılar ham logit görünüyor"))
    return bulgular


def sira_denetle(gercek: list[int], tahmin: list[int], siniflar: list[str]) -> Bulgu:
    """Model çıkış sırası siniflar.txt ile uyumlu mu? Tüm permütasyonlar arasında en iyisine bakar."""
    n, adet = len(siniflar), len(gercek)
    if adet == 0:
        return Bulgu(ATLANDI, "sinif_sirasi", "örnek görüntü yok")
    if n > EN_FAZLA_SIRA_SINIFI:
        return Bulgu(ATLANDI, "sinif_sirasi", f"{n} sınıf için permütasyon denetimi yapılmaz")
    sayim = np.zeros((n, n), dtype=int)  # sayim[model çıkışı, gerçek sınıf]
    for g, t in zip(gercek, tahmin):
        sayim[t, g] += 1
    kimlik = int(np.trace(sayim))
    en_iyi, en_iyi_dogru = tuple(range(n)), kimlik
    for p in itertools.permutations(range(n)):
        dogru = int(sum(sayim[j, p[j]] for j in range(n)))
        if dogru > en_iyi_dogru:
            en_iyi, en_iyi_dogru = p, dogru
    if en_iyi_dogru - kimlik >= max(2, adet // 4) and en_iyi_dogru >= adet / 2:
        oneri = ", ".join(siniflar[en_iyi[j]] for j in range(n))
        return Bulgu(HATA, "sinif_sirasi",
                     f"çıkış sırası siniflar.txt ile uyuşmuyor ({kimlik}/{adet} doğru); "
                     f"bu sırayla {en_iyi_dogru}/{adet}: {oneri}")
    if kimlik * n < adet * 1.5:  # şans düzeyinin 1,5 katından az
        return Bulgu(UYARI, "sinif_sirasi", f"örneklerde doğruluk düşük ({kimlik}/{adet}): model zayıf olabilir")
    return Bulgu(TAMAM, "sinif_sirasi", f"örneklerde {kimlik}/{adet} doğru")


def esik_denetle(ayar: dict) -> list[Bulgu]:
    bulgular = []
    try:
        T = float(ayar.get("T"))
        gecerli_t = math.isfinite(T) and T > 0
    except (TypeError, ValueError):
        gecerli_t = False
    if gecerli_t:
        bulgular.append(Bulgu(TAMAM, "sicaklik", f"T={T}"))
    else:
        bulgular.append(Bulgu(HATA, "sicaklik", f"T pozitif bir sayı olmalı, bulundu: {ayar.get('T')!r}"))
    esik = ayar.get("esik")
    if esik is None:
        bulgular.append(Bulgu(UYARI, "esik", "esik=null: 'emin değilim' reddi kapalı (G-27 ile kalibre edilir)"))
    elif isinstance(esik, (int, float)) and not isinstance(esik, bool) and math.isfinite(esik):
        bulgular.append(Bulgu(TAMAM, "esik", f"esik={esik}"))
    else:
        bulgular.append(Bulgu(HATA, "esik", f"esik null ya da sonlu bir sayı olmalı, bulundu: {esik!r}"))
    return bulgular


def grafik_denetle(model_yolu: Path) -> list[Bulgu]:
    """opset ve çıkıştaki olasılık düğümü; onnx paketi gerektirir (yoksa atlanır)."""
    if importlib.util.find_spec("onnx") is None:
        neden = "onnx paketi kurulu değil (pip install onnx)"
        return [Bulgu(ATLANDI, "opset", neden), Bulgu(ATLANDI, "softmax_dugumu", neden)]
    import onnx

    model = onnx.load(str(model_yolu))
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    bulgular = [Bulgu(TAMAM, "opset", f"opset {opset}") if opset == BEKLENEN_OPSET else
                Bulgu(HATA, "opset", f"opset {opset}; beklenen {BEKLENEN_OPSET} (TIDL derlemesi için)")]
    ureten = {cikis: dugum for dugum in model.graph.node for cikis in dugum.output}
    dugum = ureten.get(model.graph.output[0].name)
    while dugum is not None and dugum.op_type in GECIRGEN_DUGUMLER:
        dugum = ureten.get(dugum.input[0])
    if dugum is not None and dugum.op_type in OLASILIK_DUGUMLERI:
        bulgular.append(Bulgu(HATA, "softmax_dugumu",
                              f"çıkış {dugum.op_type} ile üretiliyor; ihraçta kaldırın (ham logit gerekli)"))
    else:
        bulgular.append(Bulgu(TAMAM, "softmax_dugumu", "çıkışta Softmax/LogSoftmax/Sigmoid yok"))
    return bulgular


def giris_denetle(oturum) -> Bulgu:
    girdiler = oturum.get_inputs()
    if len(girdiler) != 1:
        return Bulgu(HATA, "giris_boyutu", f"{len(girdiler)} giriş var; tek giriş bekleniyor")
    g = girdiler[0]
    beklenen = (1, 3, onisleme.BOYUT, onisleme.BOYUT)
    sekil = list(g.shape)
    uyuyor = (len(sekil) == 4 and (sekil[0] == 1 or not isinstance(sekil[0], int))
              and tuple(sekil[1:]) == beklenen[1:] and g.type == "tensor(float)")
    if uyuyor:
        return Bulgu(TAMAM, "giris_boyutu", f"{g.name}: {sekil} float32")
    return Bulgu(HATA, "giris_boyutu", f"{g.name}: {sekil} {g.type}; beklenen {list(beklenen)} tensor(float)")


def hizli_denetim(oturum, sinif_sayisi: int) -> list[Bulgu]:
    """Canlı demo başlarken: giriş biçimi ve tek bir boş girdide çıkış sayısı (görüntü gerekmez)."""
    giris = giris_denetle(oturum)
    if giris.seviye == HATA:
        return [giris]
    x = np.zeros((1, 3, onisleme.BOYUT, onisleme.BOYUT), dtype=np.float32)
    try:
        cikti = np.asarray(oturum.run(None, {oturum.get_inputs()[0].name: x})[0], dtype=np.float64)
    except Exception as hata:  # çalışma anı hatası: kamerayı açmadan bildir
        return [giris, Bulgu(HATA, "cikarim", f"çıkarım başarısız: {hata}")]
    bulgular = [giris] + cikti_denetle(cikti.reshape(1, -1), sinif_sayisi)
    # Tek satırlık sıfır girdide "olasılık gibi" sezgisi güvenilir değil; o denetim tam kontrolde.
    return [b for b in bulgular if b.kontrol != "softmaxsiz_cikti"]


def _ornekleri_sec(test_seti: Path, siniflar: list[str], ornek: int) -> list[tuple[Path, int]]:
    from degerlendir import ornekleri_bul

    secilen, sayac = [], [0] * len(siniflar)
    for yol, i in ornekleri_bul(test_seti, siniflar):
        if sayac[i] < ornek:
            secilen.append((yol, i))
            sayac[i] += 1
    return secilen


def _esik_oku(esik_yolu: Path) -> tuple[dict, list[Bulgu]]:
    if not esik_yolu.is_file():
        return dict(karar.VARSAYILAN), [Bulgu(UYARI, "esik_dosyasi", f"{esik_yolu} yok; varsayılan kullanılır")]
    try:
        return json.loads(esik_yolu.read_text(encoding="utf-8")), []
    except (json.JSONDecodeError, UnicodeDecodeError) as hata:
        return dict(karar.VARSAYILAN), [Bulgu(HATA, "esik_dosyasi", f"{esik_yolu} okunamadı: {hata}")]


def denetle(model_yolu: Path, siniflar_yolu: Path, esik_yolu: Path, test_seti: Path,
            artifacts: Path, ornek: int = 5) -> list[Bulgu]:
    if not Path(model_yolu).is_file():
        return [Bulgu(HATA, "model_dosyasi", f"{model_yolu} bulunamadı (G-26 çıktısı)")]
    from degerlendir import oturum_ac

    try:
        oturum, saglayici = oturum_ac(Path(model_yolu), Path(artifacts))
    except Exception as hata:  # bozuk ya da desteklenmeyen model: tek ve açık bir hata ver
        return [Bulgu(HATA, "model_dosyasi", f"onnxruntime modeli açamadı: {hata}")]
    bulgular = [Bulgu(TAMAM, "model_dosyasi", f"açıldı ({saglayici})")]
    bulgular += grafik_denetle(Path(model_yolu))
    ayar, esik_bulgulari = _esik_oku(Path(esik_yolu))
    siniflar = [s.strip() for s in Path(siniflar_yolu).read_text(encoding="utf-8").splitlines() if s.strip()]

    giris = giris_denetle(oturum)
    bulgular.append(giris)
    if giris.seviye == HATA:
        bulgular.append(Bulgu(ATLANDI, "cikarim", "giriş uyumsuz olduğu için çıkarım yapılmadı"))
    else:
        bulgular += _cikarim_denetle(oturum, siniflar, Path(test_seti), ornek)
    return bulgular + esik_bulgulari + esik_denetle(ayar)


def _cikarim_denetle(oturum, siniflar: list[str], test_seti: Path, ornek: int) -> list[Bulgu]:
    ornekler = _ornekleri_sec(test_seti, siniflar, ornek)
    if not ornekler:
        return [Bulgu(UYARI, "cikarim", f"{test_seti / 'goruntuler'} altında örnek görüntü yok")]
    girdi = oturum.get_inputs()[0].name
    logitler, sureler = [], []
    try:
        for yol, _ in ornekler:
            x = onisleme.yukle(yol)
            t0 = time.perf_counter()
            logitler.append(np.asarray(oturum.run(None, {girdi: x})[0], dtype=np.float64).reshape(-1))
            sureler.append((time.perf_counter() - t0) * 1000.0)
    except Exception as hata:  # çalışma anı hatası da bir sözleşme ihlalidir
        return [Bulgu(HATA, "cikarim", f"çıkarım başarısız: {hata}")]
    if len({len(v) for v in logitler}) != 1:
        return [Bulgu(HATA, "cikti_boyutu", "örnekler arasında çıkış boyutu değişiyor")]
    dizi = np.stack(logitler)
    bulgular = [Bulgu(TAMAM, "cikarim", f"{len(ornekler)} örnek, ortalama {np.mean(sureler):.1f} ms/örnek")]
    bulgular += cikti_denetle(dizi, len(siniflar))
    if dizi.shape[1] == len(siniflar) and np.all(np.isfinite(dizi)):
        bulgular.append(sira_denetle([i for _, i in ornekler], dizi.argmax(axis=1).tolist(), siniflar))
    return bulgular


def main() -> int:
    takim = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="model/model.onnx sözleşme kontrolü")
    ap.add_argument("--model", type=Path, default=takim / "model" / "model.onnx")
    ap.add_argument("--siniflar", type=Path, default=takim / "test-seti" / "siniflar.txt")
    ap.add_argument("--esik", type=Path, default=takim / "model" / "esik.json")
    ap.add_argument("--test-seti", type=Path, default=takim / "test-seti",
                    help="içinde goruntuler/<sinif>/ olan klasör")
    ap.add_argument("--artifacts", type=Path, default=takim / "model" / "artifacts")
    ap.add_argument("--ornek", type=int, default=5, help="sınıf başına denenecek görüntü sayısı")
    a = ap.parse_args()

    # Yollar çalışma dizini içinde olmalı (takım klasöründen ya da repo kökünden çalıştırın).
    kok = Path.cwd()
    try:
        yollar = [guvenli_yol(y, kok) for y in (a.model, a.siniflar, a.esik, a.test_seti, a.artifacts)]
    except ValueError as hata:
        print(f"[{HATA:7}] {'yol':17} {hata}")
        return 1
    bulgular = denetle(*yollar, ornek=a.ornek)
    for b in bulgular:
        print(f"[{b.seviye:7}] {b.kontrol:17} {b.mesaj}")
    hata = sum(b.seviye == HATA for b in bulgular)
    print(f"\nSonuç: {'UYGUN' if hata == 0 else f'{hata} HATA'}")
    return cikis_kodu(bulgular)


if __name__ == "__main__":
    sys.exit(main())
