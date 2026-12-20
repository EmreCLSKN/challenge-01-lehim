#!/usr/bin/env python3
"""Gazebo'da rastgele odalar uretip drone bakis acisindan etiketli goruntu toplar.

Her oda icin:
  1. ev_dunyasi.py ile rastgele bir SDF dunyasi uretilir (renkler, isik, nesne durumlari rastgele).
  2. Gazebo ekransiz (headless) baslatilir.
  3. Kamera, drone'un ucabilecegi noktalara tasinir ve hedef nesnelere bakar.
  4. boundingbox_camera'nin verdigi goruntu + 2B kutular YOLO bicimine yazilir.

Cikti:
  <cikti>/goruntuler/<ad>.jpg
  <cikti>/etiketler/<ad>.txt     (sinif x_merkez y_merkez genislik yukseklik, 0-1 arasi)
  <cikti>/siniflar.txt
"""
import argparse
import math
import os
import random
import subprocess
import sys
import threading
import time

sys.path.append("/usr/lib/python3/dist-packages")
from gz.transport13 import Node  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V  # noqa: E402
from gz.msgs10.pose_pb2 import Pose  # noqa: E402
from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402

from PIL import Image as PILImage  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ev_dunyasi import SINIFLAR, dunya_uret  # noqa: E402

DOKULU = False  # --dokulu: duvar/zemin dokulari + yaniltici esyalar (2. veri turu)
BITKILI = False  # --bitkili: lambalarin yaninda bitki ve lambaya benzeyen esyalar (3. veri turu)
ZOR = False  # --zor: --bitkili + vana arkasinda fayans, yastikli koltuklar (4. veri turu)


def zaman(stamp):
    return stamp.sec + stamp.nsec * 1e-9


class Toplayici:
    def __init__(self):
        self.kilit = threading.Lock()
        self.goruntuler = {}
        self.kutular = {}
        self.son_t = -1.0

    def goruntu_cb(self, msg):
        t = zaman(msg.header.stamp)
        with self.kilit:
            self.goruntuler[t] = msg
            self.son_t = max(self.son_t, t)
            for k in [k for k in self.goruntuler if k < t - 2.0]:
                del self.goruntuler[k]

    def kutu_cb(self, msg):
        t = zaman(msg.header.stamp)
        with self.kilit:
            self.kutular[t] = msg
            for k in [k for k in self.kutular if k < t - 2.0]:
                del self.kutular[k]

    def bekle_sonra(self, t0, zaman_asimi=5.0):
        """t0'dan sonraki ilk goruntu+kutu ciftini dondurur."""
        bitis = time.time() + zaman_asimi
        while time.time() < bitis:
            with self.kilit:
                adaylar = sorted(t for t in self.goruntuler if t > t0 and t in self.kutular)
                if adaylar:
                    t = adaylar[0]
                    return t, self.goruntuler[t], self.kutular[t]
            time.sleep(0.02)
        return None


def rpy_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def kamera_pozu_sec(rng, bilgi):
    en, boy, tavan = bilgi["en"], bilgi["boy"], bilgi["tavan"]
    pay = 0.35
    nesneler = bilgi["nesneler"]
    if nesneler and rng.random() < 0.85:
        # vanalar kucuk oldugu icin daha sik ve daha yakindan bakilir
        agirlik = {"vana": 0.45, "lamba": 0.30, "pencere": 0.25}
        tur = rng.choices(list(agirlik), weights=list(agirlik.values()))[0]
        adaylar = [n for n in nesneler if n["ad"].startswith(tur)] or nesneler
        n = rng.choice(adaylar)
        tx, ty, tz = n["xyz"]
        if n["ad"].startswith("lamba"):
            aci = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(1.1, 3.8)
        elif n["ad"].startswith("vana"):
            aci = n["yaw"] + rng.uniform(-1.0, 1.0)
            d = rng.uniform(0.5, 2.4)
        else:  # pencere: duvardaki nesnenin onunden, +-60 derece
            aci = n["yaw"] + rng.uniform(-1.05, 1.05)
            d = rng.uniform(1.0, 3.8)
        cx = tx + d * math.cos(aci)
        cy = ty + d * math.sin(aci)
        cz = rng.uniform(0.6, min(2.3, tavan - 0.3))
        cx = min(max(cx, -en / 2 + pay), en / 2 - pay)
        cy = min(max(cy, -boy / 2 + pay), boy / 2 - pay)
        dx, dy, dz = tx - cx, ty - cy, tz - cz
        yaw = math.atan2(dy, dx) + rng.uniform(-0.35, 0.35)
        pitch = -math.atan2(dz, math.hypot(dx, dy)) + rng.uniform(-0.15, 0.15)
    else:
        cx = rng.uniform(-en / 2 + pay, en / 2 - pay)
        cy = rng.uniform(-boy / 2 + pay, boy / 2 - pay)
        cz = rng.uniform(0.6, min(2.3, tavan - 0.3))
        yaw = rng.uniform(-math.pi, math.pi)
        pitch = rng.uniform(-0.3, 0.5)
    roll = rng.uniform(-0.08, 0.08)  # drone hafif yatar
    return (cx, cy, cz), rpy_quat(roll, pitch, yaw)


def yolo_satirlari(kutu_msg, w, h, min_px=8):
    satirlar = []
    for ab in kutu_msg.annotated_box:
        sinif = int(ab.label) - 1
        if sinif < 0 or sinif >= len(SINIFLAR):
            continue
        x0 = max(0.0, ab.box.min_corner.x)
        y0 = max(0.0, ab.box.min_corner.y)
        x1 = min(float(w), ab.box.max_corner.x)
        y1 = min(float(h), ab.box.max_corner.y)
        if x1 - x0 < min_px or y1 - y0 < min_px:
            continue
        satirlar.append(f"{sinif} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                        f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
    return satirlar


def oda_topla(tohum, cikti, kare_sayisi, onek, gz_bekle=10.0):
    gecici = f"/tmp/ev_{onek}_{tohum}"
    os.makedirs(gecici, exist_ok=True)
    sdf = os.path.join(gecici, "ev.sdf")
    bilgi = dunya_uret(tohum, sdf, os.path.join(gecici, "ev.json"), dokulu=DOKULU, bitkili=BITKILI, zor=ZOR)
    w, h = bilgi["kamera"]["w"], bilgi["kamera"]["h"]

    log = open(os.path.join(gecici, "gz.log"), "w")
    gz = subprocess.Popen(["gz", "sim", "-s", "-r", "--headless-rendering", sdf],
                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    node = Node()
    top = Toplayici()
    # temiz goruntu (kutu cizilmemis) ayri RGB kameradan; kutularla zaman damgasi eslenir
    node.subscribe(Image, "/kamera/goruntu", top.goruntu_cb)
    node.subscribe(AnnotatedAxisAligned2DBox_V, "/kamera/kutular", top.kutu_cb)
    rng = random.Random(tohum * 7919 + 13)
    yazilan = 0
    try:
        bas = time.time()
        while top.son_t < 0 and time.time() - bas < gz_bekle + 20:
            time.sleep(0.2)
        if top.son_t < 0:
            print(f"[oda {tohum}] goruntu gelmedi, atlaniyor", flush=True)
            return 0
        deneme = 0
        while yazilan < kare_sayisi and deneme < kare_sayisi * 3:
            deneme += 1
            (x, y, z), (qx, qy, qz, qw) = kamera_pozu_sec(rng, bilgi)
            p = Pose()
            p.name = "kamera"
            p.position.x, p.position.y, p.position.z = x, y, z
            p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = qx, qy, qz, qw
            with top.kilit:
                t0 = top.son_t
            ok, _ = node.request("/world/ev/set_pose", p, Pose, Boolean, 2000)
            if not ok:
                continue
            # pozun islenmesi icin bir kare atla, sonraki kareyi al
            r = top.bekle_sonra(t0 + 0.1)
            if r is None:
                continue
            _, img_msg, kutu_msg = r
            satirlar = yolo_satirlari(kutu_msg, w, h)
            if not satirlar and rng.random() > 0.15:  # bos kareleri seyrek tut
                continue
            ad = f"{onek}_{tohum:04d}_{yazilan:03d}"
            PILImage.frombytes("RGB", (img_msg.width, img_msg.height), img_msg.data).save(
                os.path.join(cikti, "goruntuler", ad + ".jpg"), quality=92)
            with open(os.path.join(cikti, "etiketler", ad + ".txt"), "w") as f:
                f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
            yazilan += 1
    finally:
        os.killpg(gz.pid, 15)
        try:
            gz.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(gz.pid, 9)
        log.close()
    return yazilan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--oda-baslangic", type=int, default=0)
    ap.add_argument("--oda-sayisi", type=int, default=2)
    ap.add_argument("--kare", type=int, default=40, help="oda basina kare")
    ap.add_argument("--onek", default="sim")
    ap.add_argument("--dokulu", action="store_true", help="dokulu odalar ve yaniltici esyalar")
    ap.add_argument("--bitkili", action="store_true", help="--dokulu + lambalarin yaninda bitkiler")
    ap.add_argument("--zor", action="store_true", help="--bitkili + vana arkasinda fayans, yastikli koltuklar")
    a = ap.parse_args()
    global DOKULU, BITKILI, ZOR
    DOKULU = a.dokulu or a.bitkili or a.zor
    BITKILI = a.bitkili or a.zor
    ZOR = a.zor
    os.makedirs(os.path.join(a.cikti, "goruntuler"), exist_ok=True)
    os.makedirs(os.path.join(a.cikti, "etiketler"), exist_ok=True)
    with open(os.path.join(a.cikti, "siniflar.txt"), "w") as f:
        f.write("\n".join(SINIFLAR) + "\n")
    toplam = 0
    for t in range(a.oda_baslangic, a.oda_baslangic + a.oda_sayisi):
        bas = time.time()
        n = oda_topla(t, a.cikti, a.kare, a.onek)
        toplam += n
        print(f"[oda {t}] {n} kare, {time.time() - bas:.1f} sn, toplam {toplam}", flush=True)


if __name__ == "__main__":
    main()
