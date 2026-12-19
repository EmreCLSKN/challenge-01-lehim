# dosya: model_yukle.py — v1: SAM3'ü hızlı motorla açar; açılamazsa yedek (sıralı) motora geçer
#
# Hızlı motor (c7x_zincir.c) bütün parçaları C7x'te hep yüklü tutar ve bunun için /dev/mem ile C7x'in ara alanına erişir. Bu bir kartta
# mümkün olmazsa uygulama durmasın diye, parçaları her karede sırayla yükleyen eski düzen yedekte durur: aynı sonucu verir, ~%20 yavaştır.
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(os.path.dirname(HERE), "model", "canli", "336x336")


def load_model(folder=MODEL, backup=False):
    """-> model. model.backup: yedek motor mu kullanılıyor?"""
    if not os.path.isfile(os.path.join(folder, "zincir.json")):
        raise SystemExit(f"{folder} içinde model yok: önce model/indir.txt indirilmeli ve kurulum.sh çalıştırılmalı.")
    if not backup:
        try:
            from sam3_hizli import FastSam3
            model = FastSam3(folder)
            model.backup = False
            return model
        except (RuntimeError, OSError, SystemExit) as error:
            print(f"UYARI: hızlı motor açılamadı ({error}); yedek motora geçiliyor", file=sys.stderr, flush=True)
    engine = os.path.join(HERE, "yedek_motor")
    if engine not in sys.path:                                # alt süreç de modülü bu listeden bulur
        sys.path.append(engine)
    from sam3_sirali import FastSam3 as SerialSam3
    model = SerialSam3(folder)
    model.backup = True
    return model
