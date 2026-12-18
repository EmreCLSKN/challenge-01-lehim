#!/usr/bin/env python3
"""PX4 drone ucarken Gazebo'dan kayit alir.

- /drone/kamera_image + /drone/kamera : drone'un on kamerasi + etiketli nesne kutulari
    -> <cikti>/drone/kare_XXXXX.jpg ve .txt (YOLO bicimi, yer gercegi)
- /takip/kamera : drone'u disaridan izleyen kamera (videoda drone'un kendisini gostermek icin)
    -> <cikti>/takip/kare_XXXXX.jpg
- /world/ev/pose/info : drone konumu -> <cikti>/konum.csv; takip kamerasi bu konuma gore hareket ettirilir.
<cikti>/dur dosyasi olusunca ya da SIGTERM gelince durur.
"""
import argparse
import json
import math
import os
import signal
import sys
import threading
import time

sys.path.append("/usr/lib/python3/dist-packages")
from gz.transport13 import Node  # noqa: E402
from gz.msgs10.image_pb2 import Image  # noqa: E402
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import AnnotatedAxisAligned2DBox_V  # noqa: E402
from gz.msgs10.pose_pb2 import Pose  # noqa: E402
from gz.msgs10.pose_v_pb2 import Pose_V  # noqa: E402
from gz.msgs10.boolean_pb2 import Boolean  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from veri_uret import rpy_quat, yolo_satirlari, zaman  # noqa: E402


class Kaydedici:
    def __init__(self, cikti, bilgi, drone_adi):
        self.cikti = cikti
        self.bilgi = bilgi
        self.drone_adi = drone_adi
        self.kilit = threading.Lock()
        self.kutular = {}
        self.n_drone = 0
        self.n_takip = 0
        self.poz = None  # (t, x, y, z, yaw)
        self.son_yazilan_poz_t = -1.0
        self.bekleyen = []
        os.makedirs(os.path.join(cikti, "drone"), exist_ok=True)
        os.makedirs(os.path.join(cikti, "takip"), exist_ok=True)
        self.konum_f = open(os.path.join(cikti, "konum.csv"), "w")
        self.konum_f.write("t,x,y,z,yaw\n")
        self.zaman_f = open(os.path.join(cikti, "kareler.csv"), "w")
        self.zaman_f.write("tur,no,t\n")

    def kutu_cb(self, msg):
        with self.kilit:
            t = zaman(msg.header.stamp)
            self.kutular[t] = msg
            for k in [k for k in self.kutular if k < t - 2.0]:
                del self.kutular[k]

    def drone_cb(self, msg):
        # gz-transport geri cagirimlari ayni is parcaciginda calisabilir: burada bekleme yapma,
        # eslestirmeyi ana dongu (isle) yapar
        with self.kilit:
            self.bekleyen.append((time.time(), msg))

    def isle(self, hepsi=False):
        while True:
            with self.kilit:
                if not self.bekleyen:
                    return
                gelis, msg = self.bekleyen[0]
                t = zaman(msg.header.stamp)
                kutu = self.kutular.get(t)
                if kutu is None and not hepsi and time.time() - gelis < 0.5:
                    return
                self.bekleyen.pop(0)
            self.kaydet(msg, t, kutu)

    def kaydet(self, msg, t, kutu):
        ad = f"kare_{self.n_drone:05d}"
        PILImage.frombytes("RGB", (msg.width, msg.height), msg.data).save(
            os.path.join(self.cikti, "drone", ad + ".jpg"), quality=92)
        satirlar = yolo_satirlari(kutu, msg.width, msg.height) if kutu is not None else []
        with open(os.path.join(self.cikti, "drone", ad + ".txt"), "w") as f:
            f.write("\n".join(satirlar) + ("\n" if satirlar else ""))
        with self.kilit:
            self.zaman_f.write(f"drone,{self.n_drone},{t:.3f}\n")
            self.n_drone += 1

    def takip_cb(self, msg):
        t = zaman(msg.header.stamp)
        PILImage.frombytes("RGB", (msg.width, msg.height), msg.data).save(
            os.path.join(self.cikti, "takip", f"kare_{self.n_takip:05d}.jpg"), quality=88)
        with self.kilit:
            self.zaman_f.write(f"takip,{self.n_takip},{t:.3f}\n")
            self.n_takip += 1

    def poz_cb(self, msg):
        for p in msg.pose:
            if p.name == self.drone_adi:
                q = p.orientation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                t = zaman(msg.header.stamp)
                with self.kilit:
                    self.poz = (t, p.position.x, p.position.y, p.position.z, yaw)
                    if t - self.son_yazilan_poz_t >= 0.05:
                        self.son_yazilan_poz_t = t
                        self.konum_f.write(f"{t:.3f},{p.position.x:.3f},{p.position.y:.3f},"
                                           f"{p.position.z:.3f},{yaw:.3f}\n")
                break

    def takip_hedefi(self, poz, onceki):
        """Takip kamerasi: drone'un arkasinda ve biraz yukarisinda, oda icinde kalacak sekilde."""
        _, x, y, z, yaw = poz
        en, boy, tavan = self.bilgi["en"], self.bilgi["boy"], self.bilgi["tavan"]
        pay = 0.25
        hx = min(max(x - 2.0 * math.cos(yaw) - 0.8 * math.sin(yaw), -en / 2 + pay), en / 2 - pay)
        hy = min(max(y - 2.0 * math.sin(yaw) + 0.8 * math.cos(yaw), -boy / 2 + pay), boy / 2 - pay)
        hz = min(max(z + 0.7, 1.0), tavan - 0.2)
        if onceki is not None:  # yumusak hareket
            a = 0.08
            hx = onceki[0] + a * (hx - onceki[0])
            hy = onceki[1] + a * (hy - onceki[1])
            hz = onceki[2] + a * (hz - onceki[2])
        return hx, hy, hz

    def kapat(self):
        self.konum_f.close()
        self.zaman_f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--bilgi", required=True)
    ap.add_argument("--drone", default="x500_ev_0")
    a = ap.parse_args()
    bilgi = json.load(open(a.bilgi))
    k = Kaydedici(a.cikti, bilgi, a.drone)
    node = Node()
    node.subscribe(AnnotatedAxisAligned2DBox_V, "/drone/kamera", k.kutu_cb)
    node.subscribe(Image, "/drone/goruntu", k.drone_cb)  # temiz goruntu (kutu cizilmemis)
    node.subscribe(Image, "/takip/kamera", k.takip_cb)
    node.subscribe(Pose_V, "/world/ev/pose/info", k.poz_cb)

    dur = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: dur.set())
    signal.signal(signal.SIGINT, lambda *_: dur.set())
    takip = None
    son_rapor = time.time()
    while not dur.is_set() and not os.path.exists(os.path.join(a.cikti, "dur")):
        k.isle()
        with k.kilit:
            poz = k.poz
        if poz is not None:
            takip = k.takip_hedefi(poz, takip)
            dx, dy, dz = poz[1] - takip[0], poz[2] - takip[1], poz[3] - takip[2]
            yaw = math.atan2(dy, dx)
            pitch = -math.atan2(dz, math.hypot(dx, dy))
            p = Pose()
            p.name = "takip_kamera"
            p.position.x, p.position.y, p.position.z = takip
            (p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w) = rpy_quat(0, pitch, yaw)
            node.request("/world/ev/set_pose", p, Pose, Boolean, 500)
        if time.time() - son_rapor > 10:
            son_rapor = time.time()
            print(f"kayit: drone {k.n_drone} kare, takip {k.n_takip} kare, poz {poz and [round(v, 2) for v in poz[1:]]}",
                  flush=True)
        time.sleep(0.04)
    time.sleep(0.5)
    k.isle(hepsi=True)
    k.kapat()
    print(f"kayit bitti: drone {k.n_drone}, takip {k.n_takip}", flush=True)


if __name__ == "__main__":
    main()
