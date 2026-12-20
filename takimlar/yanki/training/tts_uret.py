"""Yalnız eğitim için Türkçe acil kelime klipleri üretir (CPU).

--sadece-sentez: TTS ortamında <cikti>/_sentez/ altına 16 kHz cümleler ve
konuşmacı başına JSONL kayıtları yazar. --sadece-kes: MMS_FA ortamında bu
kayıtları okuyup cv_kes.Hizalayici ile hedefi keser; TTS paketlerini yüklemez.
İkisi verilmezse aşamalar sırayla çalışır. Motorlar ayrı süreçlerde kapanır;
XTTS ile MMS_FA aynı anda bellekte tutulmaz. Çıktı yalnız yeni dizinde üretilir.

Sonuç: <cikti>/<ascii kök>/tts..._nohash_*.wav ve KAYNAKLAR.csv.
Eğitim hattında --sadece-egitim-onek tts (kabukta TTS_ONEK=tts) kullanılmalı.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import wave
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dsp  # noqa: E402

KOKLER = "yardım,acil,kaza,düştü,tehlike,kurtar,yangın"
PIPER_SESLER = ("dfki",)  # Hugging Face rhasspy/piper-voices: Türkçe yalnız dfki var
XTTS_MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"
ALANLAR = ["dosya", "sinif", "bicim", "konusmaci", "kaynak", "kayit", "lisans"]
ROMAN = str.maketrans("çğıöşü", "cgiosu")

# Her biçime anlamca uygun iki taşıyıcı eklenir: kök başına 6 * 3 = 18 metin.
# Hedef tam sözcük olarak işaretlenir; yardımcı/kazan*/aciliyet hiç üretilmez.
BICIMLER = {
    "yardım": [
        ("yardım", "lütfen {k} edin", "bana {k} edin"),
        ("yardıma", "{k} ihtiyacım var", "hemen {k} gelin"),
        ("yardımı", "{k} hemen gönderin", "{k} bekliyoruz"),
        ("yardımın", "{k} gelmesi gerekiyor", "{k} gelmesini bekliyoruz"),
        ("yardımlar", "{k} yola çıktı", "{k} buraya gelsin"),
        ("yardımları", "{k} buraya gönderin", "{k} bekliyoruz"),
    ],
    "acil": [
        ("acil", "burada {k} bir durum var", "bu çok {k}"),
        ("acilen", "{k} gelin", "{k} çıkmamız gerekiyor"),
        ("acile", "{k} gidiyoruz", "onu {k} götürün"),
        ("acilde", "{k} bekliyoruz", "şu an {k} bir hasta var"),
        ("acilden", "{k} arıyorum", "{k} destek istiyoruz"),
        ("acildir", "durum {k}", "bu çağrı {k}"),
    ],
    "kaza": [
        ("kaza", "burada {k} var", "yolda {k} oldu"),
        ("kazada", "{k} yaralandım", "{k} biri sıkıştı"),
        ("kazaya", "bir {k} şahit olduk", "{k} müdahale edin"),
        ("kazayı", "{k} gördüm", "{k} hemen bildirin"),
        ("kazası", "trafik {k} oldu", "burada iş {k} var"),
        ("kazadan", "{k} sonra buradayız", "{k} sağ çıktık"),
    ],
    "düştü": [
        ("düştü", "biri yere {k}", "çocuk merdivenden {k}"),
        ("düştüm", "yere {k}", "merdivenden {k}"),
        ("düştün", "yere {k}", "çok kötü {k}"),
        ("düştük", "yere {k}", "hepimiz {k}"),
        ("düştünüz", "yere {k}", "merdivenden {k}"),
        ("düştüler", "suya {k}", "çocuklar yere {k}"),
    ],
    "tehlike": [
        ("tehlike", "burada {k} var", "büyük {k} var"),
        ("tehlikeli", "burası çok {k}", "bu yol {k}"),
        ("tehlikede", "bir çocuk {k}", "hayatımız {k}"),
        ("tehlikeye", "{k} yaklaşmayın", "kendinizi {k} atmayın"),
        ("tehlikeyi", "{k} fark ettim", "{k} hemen bildirin"),
        ("tehlikeden", "{k} uzak durun", "{k} uzaklaşın"),
    ],
    "kurtar": [
        ("kurtar", "beni {k}", "lütfen çocuğu {k}"),
        ("kurtarın", "bizi {k}", "lütfen onu {k}"),
        ("kurtarınız", "bizi {k}", "çocuğu {k}"),
        ("kurtaralım", "onu {k}", "önce çocuğu {k}"),
        ("kurtarmaya", "bizi {k} gelin", "onu {k} çalışıyoruz"),
        ("kurtarılmalı", "bu çocuk {k}", "içeridekiler {k}"),
    ],
    "yangın": [
        ("yangın", "burada {k} var", "binada {k} çıktı"),
        ("yangında", "{k} biri kaldı", "{k} mahsur kaldık"),
        ("yangına", "{k} müdahale edin", "{k} yaklaşmayın"),
        ("yangını", "{k} söndürün", "{k} hemen bildirin"),
        ("yangından", "{k} kaçıyoruz", "{k} uzak durun"),
        ("yangının", "{k} önünü kesin", "{k} büyümesini önleyin"),
    ],
}


def metinler(kok):
    for bicim, *sablonlar in BICIMLER[kok]:
        for sablon in ("{k}!", *sablonlar):
            yield bicim, sablon.format(k=bicim)


def secimler(deger, izin):
    liste = list(dict.fromkeys(v.strip() for v in deger.split(",") if v.strip()))
    if not liste or any(v not in izin for v in liste):
        raise ValueError(f"geçersiz seçim: {deger}; seçenekler: {', '.join(izin)}")
    return liste


def piper_lisansi(model):
    """Sesin yerel model kartındaki lisans satırlarını aynen kaydet; tahmin etme."""
    adaylar = [model.with_suffix(".MODEL_CARD"), Path(str(model) + ".MODEL_CARD"),
               model.with_suffix(".MODEL_CARD.md"), model.parent / model.stem / "MODEL_CARD"]
    for yol in adaylar:
        if not yol.is_file():
            continue
        metin = yol.read_text(encoding="utf-8-sig")
        lisanslar = re.findall(r"(?im)^\s*(?:[-*#]\s*)*(?:license|licence|lisans)\s*:\s*([^\r\n]+)", metin)
        if lisanslar:
            return "; ".join(dict.fromkeys(s.strip() for s in lisanslar)), str(yol)
    raise ValueError(f"{model}: lisans içeren MODEL_CARD yok. Sesin kendi kartını "
                     f"{model.with_suffix('.MODEL_CARD')} yoluna koyun.")


def ses_duzenle(yol, yari_ton):
    """Yeniden örnekleyerek ±2 yarım ton; süre de hafif değişir, hizalama sonra yapılır."""
    x, fs = dsp.ses_oku(yol)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"geçersiz sentez: {yol}")
    etkin_fs = int(round(fs * 2 ** (yari_ton / 12)))
    x = dsp.yeniden_ornekle(x, etkin_fs, dsp.FS_SES)
    x *= min(1.0, 0.98 / (float(np.max(np.abs(x))) + 1e-8))
    dsp.wav_yaz(yol, x)


def konusmaci_uret(a, motor, ses, kimlik, lisans, model, sentezle, lisans_karti=""):
    """Her konuşmacı ayrı JSONL kullanır; ayar seçimleri işçi sırasından bağımsızdır."""
    if not re.fullmatch(r"tts[a-z0-9]{1,13}", kimlik):
        raise ValueError(f"geçersiz konuşmacı kimliği: {kimlik}")
    out = Path(a.cikti)
    kayit_yolu = out / "_sentez" / f"{kimlik}.jsonl"
    n = 0
    with open(kayit_yolu, "x", encoding="utf-8") as f:
        for kok in a.kokler:
            for i, (bicim, metin) in enumerate(metinler(kok)):
                for tekrar in range(a.tekrar):
                    stem = f"{kok.translate(ROMAN)}_{i:02d}_{tekrar:03d}_s{a.tohum}"
                    tohum = zlib.crc32(f"{kimlik}/{stem}".encode("utf-8"))
                    rng = np.random.default_rng(tohum)
                    if motor == "piper":
                        ayarlar = dict(length_scale=float(rng.uniform(0.8, 1.25)),
                                       noise_scale=float(rng.uniform(0.5, 0.9)),
                                       noise_w=float(rng.uniform(0.5, 1.0)))
                    else:
                        ayarlar = dict(temperature=float(rng.uniform(0.6, 0.9)),
                                       speed=float(rng.uniform(0.85, 1.2)))
                    yari_ton = float(rng.uniform(-2, 2))
                    ad = f"{kimlik}_nohash_{stem}.wav"
                    ham = Path("_sentez") / kimlik / ad
                    hedef = Path(kok.translate(ROMAN)) / ad
                    yol = out / ham
                    yol.parent.mkdir(parents=True, exist_ok=True)
                    sentezle(metin, yol, ayarlar, tohum)
                    ses_duzenle(yol, yari_ton)
                    r = dict(dosya=hedef.as_posix(), ham=ham.as_posix(), sinif=kok,
                             bicim=bicim, metin=metin, konusmaci=kimlik, ses=ses,
                             kaynak=f"tts-{motor}", kayit=stem, lisans=lisans,
                             model=str(model), lisans_karti=lisans_karti,
                             tohum=tohum, yari_ton=yari_ton, ayarlar=ayarlar)
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    n += 1
            print(f"{kimlik}: {kok} tamam ({n} cümle)", flush=True)
    return n


def piper_uret(is_tanimi):
    a, ses, model, lisans, kart = is_tanimi
    try:
        piper = importlib.import_module("piper_tts")
    except ModuleNotFoundError as e:
        if e.name != "piper_tts":
            raise
        piper = importlib.import_module("piper")
    import onnxruntime as ort

    ort.set_seed(a.tohum % (2**31))
    # Her Piper işçisi bir CPU iş parçacığı kullanır; toplamı --is-sayisi sınırlar.
    # load() oturum ayarı almadığından aynı yapılandırıcıyı doğrudan kullanırız.
    secenek = ort.SessionOptions()
    secenek.intra_op_num_threads = 1
    secenek.inter_op_num_threads = 1
    config_modulu = importlib.import_module(f"{piper.__name__}.config")
    config = config_modulu.PiperConfig.from_dict(
        json.loads(Path(str(model) + ".json").read_text(encoding="utf-8")))
    voice = piper.PiperVoice(
        config=config, session=ort.InferenceSession(str(model), sess_options=secenek,
                                                    providers=["CPUExecutionProvider"]))

    def sentezle(metin, yol, ayarlar, tohum):
        with wave.open(str(yol), "wb") as wav:
            if hasattr(voice, "synthesize_wav"):
                cfg = piper.SynthesisConfig(length_scale=ayarlar["length_scale"],
                                            noise_scale=ayarlar["noise_scale"],
                                            noise_w_scale=ayarlar["noise_w"])
                voice.synthesize_wav(metin, wav, syn_config=cfg)
            else:
                # piper-tts 1.2 API'si noise_w parametresini doğrudan alır.
                voice.synthesize(metin, wav, **ayarlar)

    return konusmaci_uret(a, "piper", ses, f"ttspiper{ses}", lisans, model, sentezle, kart)


def xtts_uret(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    from TTS.api import TTS

    torch.set_num_threads(a.is_sayisi)
    tts = TTS(model_name=XTTS_MODEL).to("cpu")
    # Hazır stüdyo konuşmacıları; kullanıcı kaydı veya klonlama girdisi yoktur.
    sesler = sorted(set(tts.speakers or []))
    if not sesler:
        raise ValueError("XTTS hazır konuşmacı listesi boş")
    if a.xtts_konusmaci_sayisi:
        sesler = sesler[:a.xtts_konusmaci_sayisi]

    def sentezle(metin, yol, ayarlar, tohum):
        random.seed(tohum)
        np.random.seed(tohum)
        torch.manual_seed(tohum)
        with torch.inference_mode():
            tts.tts_to_file(text=metin, speaker=ses, language="tr", file_path=str(yol),
                            split_sentences=False, **ayarlar)

    toplam = 0
    for i, ses in enumerate(sesler):
        toplam += konusmaci_uret(a, "xtts", ses, f"ttsxtts{i:02d}",
                                 "CPML (XTTS v2, ticari olmayan)", XTTS_MODEL, sentezle)
    return toplam


def sentez(a):
    out = Path(a.cikti)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} boş değil; sentez için yeni bir --cikti kullanın")
    isler = []
    if "piper" in a.motorlar:
        for ses in PIPER_SESLER:
            model = Path(a.piper_dizin) / f"tr_TR-{ses}-medium.onnx"
            if not model.is_file() or not Path(str(model) + ".json").is_file():
                raise FileNotFoundError(f"Piper modeli veya .onnx.json dosyası eksik: {model}")
            lisans, kart = piper_lisansi(model)
            isler.append((a, ses, model, lisans, kart))
    (out / "_sentez").mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    toplam = 0
    if isler:
        with ctx.Pool(min(a.is_sayisi, len(isler))) as havuz:
            toplam += sum(havuz.map(piper_uret, isler))
    if "xtts" in a.motorlar:
        # Tek süreç; havuz kapanınca XTTS belleği MMS_FA yüklenmeden serbest kalır.
        with ctx.Pool(1) as havuz:
            toplam += havuz.apply(xtts_uret, (a,))
    (out / "_sentez" / "TAMAM.json").write_text(
        json.dumps(dict(cumle=toplam, kokler=a.kokler, motorlar=a.motorlar), ensure_ascii=False),
        encoding="utf-8")
    print(f"sentez tamam: {toplam} cümle -> {out}/_sentez", flush=True)


def kes(a):
    out = Path(a.cikti)
    if not (out / "_sentez" / "TAMAM.json").is_file():
        raise ValueError("Tamamlanmış sentez yok; önce --sadece-sentez çalıştırın")
    csv_yol = out / "KAYNAKLAR.csv"
    if csv_yol.exists():
        raise FileExistsError(f"kesim zaten var: {csv_yol}")
    # Bu içe aktarma yalnız kesimde yapılır; sentez ortamında torchaudio gerekmez.
    from cv_kes import Hizalayici, kelimelere_bol
    import torch

    torch.set_num_threads(a.is_sayisi)
    hz = Hizalayici()
    sayac, atilan = Counter(), Counter()
    gecici = csv_yol.with_suffix(".csv.tmp")
    gorulen = set()
    with open(gecici, "w", encoding="utf-8", newline="") as f:
        yaz = csv.DictWriter(f, fieldnames=ALANLAR)
        yaz.writeheader()
        for manifest in sorted((out / "_sentez").glob("*.jsonl")):
            with open(manifest, encoding="utf-8") as giris:
                for satir in giris:
                    r = json.loads(satir)
                    if r["sinif"] not in a.kokler or r["kaynak"] not in {f"tts-{m}" for m in a.motorlar}:
                        continue
                    hedef = out / r["dosya"]
                    ham = out / r["ham"]
                    # Kayıt dosyası taşıma sırasında bozulduysa çıktı dışına yazma.
                    for p in (hedef, ham):
                        if not p.resolve().is_relative_to(out.resolve()):
                            raise ValueError(f"çıktı dışına çıkan kayıt: {p}")
                    if r["dosya"] in gorulen:
                        raise ValueError(f"yinelenen sentez kaydı: {r['dosya']}")
                    gorulen.add(r["dosya"])
                    ws = kelimelere_bol(r["metin"])
                    if ws.count(r["bicim"]) != 1:
                        raise ValueError(f"hedef metinde tek kez geçmeli: {r['metin']}")
                    x, fs = dsp.ses_oku(ham)
                    x = dsp.yeniden_ornekle(x, fs, dsp.FS_SES)
                    h = hz.hizala(x, ws)
                    if h is None:
                        atilan["hizalanamadı"] += 1
                        continue
                    b, s, g = h[ws.index(r["bicim"])]
                    if not np.isfinite(g) or g < a.guven:
                        atilan["düşük güven"] += 1
                        continue
                    if s <= b or s - b > dsp.FS_SES:
                        atilan["uzun/geçersiz"] += 1
                        continue
                    # cv_kes ile aynı 50 ms pay ve ortalanmış 1 s PCM16/mono biçimi.
                    pay = int(0.05 * dsp.FS_SES)
                    klip = dsp.sabit_uzunluk(x[max(0, b - pay):s + pay])
                    dsp.wav_yaz(hedef, klip)
                    yaz.writerow({alan: r[alan] for alan in ALANLAR})
                    sayac[r["sinif"]] += 1
            print(f"kesim: {manifest.stem}; klipler {dict(sayac)}", flush=True)
    if not sayac:
        raise ValueError(f"hiç klip kesilemedi; atılanlar: {dict(atilan)}")
    gecici.replace(csv_yol)
    print(f"kesim tamam: {dict(sayac)}; atılanlar: {dict(atilan)} -> {csv_yol}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kokler", default=KOKLER, help="Türkçe kökler, virgülle")
    ap.add_argument("--motorlar", default="piper,xtts", help="piper,xtts (virgülle)")
    ap.add_argument("--tekrar", type=int, default=1, help="metin başına varyasyon sayısı")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--is-sayisi", type=int, default=1,
                    help="Piper işçi sayısı; tek süreçli XTTS/MMS_FA için CPU iş parçacığı sayısı")
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--xtts-konusmaci-sayisi", type=int, default=0, help="0: hazır konuşmacıların hepsi")
    ap.add_argument("--piper-dizin", default="data/tts/piper")
    ap.add_argument("--guven", type=float, default=0.35, help="MMS_FA hizalama alt sınırı (cv_kes ile aynı)")
    asama = ap.add_mutually_exclusive_group()
    asama.add_argument("--sadece-sentez", action="store_true")
    asama.add_argument("--sadece-kes", action="store_true")
    a = ap.parse_args()
    try:
        a.kokler = secimler(a.kokler, BICIMLER)
        a.motorlar = secimler(a.motorlar, ("piper", "xtts"))
        if a.tekrar < 1 or a.is_sayisi < 1 or a.xtts_konusmaci_sayisi < 0 or not 0 <= a.guven <= 1:
            raise ValueError("tekrar/iş sayısı pozitif, konuşmacı sayısı >= 0, güven 0..1 olmalı")
        if not a.sadece_kes:
            sentez(a)
        if not a.sadece_sentez:
            kes(a)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        ap.exit(1, f"hata: {e}\n")


if __name__ == "__main__":
    main()
