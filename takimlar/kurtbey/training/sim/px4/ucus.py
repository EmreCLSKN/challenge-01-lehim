#!/usr/bin/env python3
"""PX4 SITL drone'u sanal evde otonom uçurur (MAVSDK, offboard konum kontrolu).

Gorev (ev asistani senaryosu):
  1. Oda ortasindaki sarj istasyonundan kalk.
  2. Sirayla her nesnenin (vana, lamba, perde) onune git, ona don, havada bekle (kamera bakar).
  3. Sarj istasyonuna don ve in.

Koordinatlar: Gazebo dunyasi ENU (x=dogu, y=kuzey, z=yukari). PX4 yerel cercevesi NED:
  N = y, E = x, D = -(z - z_kalkis);  yaw_NED = 90 - yaw_ENU (derece)
"""
import argparse
import asyncio
import json
import math
import sys
import time

from mavsdk import System
from mavsdk.offboard import OffboardError, PositionNedYaw

HIZ = 0.6          # m/s, ev icinde yavas ve guvenli
BEKLE_SN = 3.0     # her nesnenin onunde havada bekleme suresi
SETPOINT_HZ = 20


class SimSaati:
    """Bekleme surelerini Gazebo simulasyon saatine gore olcer.

    Bilgisayar yuklu oldugunda simulasyon gercek zamandan yavas akar; duvar saatiyle beklenirse
    drone simulasyon zamaninda planlanandan hizli hareket eder. Gazebo baglantisi yoksa duvar saati.
    """

    def __init__(self, dunya="ev"):
        self.t = None
        try:
            sys.path.append("/usr/lib/python3/dist-packages")
            from gz.transport13 import Node
            from gz.msgs10.clock_pb2 import Clock
            self.node = Node()
            self.node.subscribe(Clock, f"/world/{dunya}/clock", self._cb)
        except Exception as e:  # gz python baglamalari yoksa
            print("sim saati yok, duvar saati kullaniliyor:", e)
            self.node = None

    def _cb(self, msg):
        self.t = msg.sim.sec + msg.sim.nsec * 1e-9

    async def uyu(self, sn):
        if self.node is None or self.t is None:
            await asyncio.sleep(sn)
            return
        hedef = self.t + sn
        while self.t < hedef:
            await asyncio.sleep(0.005)


SAAT = None


async def uyu(sn):
    await SAAT.uyu(sn)


def enu_to_ned(x, y, z, z0):
    return y, x, -(z - z0)


def yaw_ned_deg(yaw_enu):
    return (90.0 - math.degrees(yaw_enu) + 180.0) % 360.0 - 180.0


def gorus_noktalari(bilgi):
    """Her nesne icin (x, y, z, yaw_enu, ad) bakis noktasi (dunya ENU)."""
    en, boy, tavan = bilgi["en"], bilgi["boy"], bilgi["tavan"]
    pay = 0.55  # duvarlara yaklasma payi (drone yaricapi ~0.35 m)
    noktalar = []
    for n in bilgi["nesneler"]:
        tx, ty, tz = n["xyz"]
        if n["ad"].startswith("lamba"):
            a, d = math.atan2(-ty, -tx), 2.0
            hz = 1.55
        elif n["ad"].startswith("vana"):
            # kamera govde merkezinin ~0.25 m ustunde ve 15 derece asagi egik: vana goruntu ortasina gelsin
            a, d = n["yaw"], 1.0
            hz = tz + 0.02
        else:  # pencere / perde
            a, d = n["yaw"], 2.2
            hz = tz + 0.25
        hx = min(max(tx + d * math.cos(a), -en / 2 + pay), en / 2 - pay)
        hy = min(max(ty + d * math.sin(a), -boy / 2 + pay), boy / 2 - pay)
        hz = min(max(hz, 0.8), tavan - 0.6)
        yaw = math.atan2(ty - hy, tx - hx)
        noktalar.append((hx, hy, hz, yaw, n["ad"]))
    # en yakin komsu sirasi: sarj istasyonundan baslayip kisa bir tur
    sira, kalan, cx, cy = [], noktalar[:], 0.0, 0.0
    while kalan:
        k = min(kalan, key=lambda p: math.hypot(p[0] - cx, p[1] - cy))
        sira.append(k)
        kalan.remove(k)
        cx, cy = k[0], k[1]
    return sira


async def bekle_baglanti(drone, zaman_asimi=60):
    bas = time.time()
    async for s in drone.core.connection_state():
        if s.is_connected:
            return
        if time.time() - bas > zaman_asimi:
            raise TimeoutError("PX4 baglantisi yok")


async def bekle_saglik(drone, zaman_asimi=90):
    bas = time.time()
    async for h in drone.telemetry.health():
        if h.is_global_position_ok and h.is_home_position_ok and h.is_local_position_ok:
            return
        if time.time() - bas > zaman_asimi:
            raise TimeoutError(f"konum hazir degil: {h}")


async def konum_ned(drone):
    async for p in drone.telemetry.position_velocity_ned():
        return p.position.north_m, p.position.east_m, p.position.down_m


async def git(drone, bas, son, kayit, etiket):
    """bas/son: (N, E, D, yaw_deg). Yumusak (smoothstep) ara noktalarla akici uçus."""
    d = math.dist(bas[:3], son[:3])
    dyaw = (son[3] - bas[3] + 180.0) % 360.0 - 180.0
    sure = max(d / HIZ, abs(dyaw) / 45.0, 1.5)
    adim = int(sure * SETPOINT_HZ)
    kayit.append({"t": time.time(), "olay": f"git:{etiket}"})
    for i in range(1, adim + 1):
        s = i / adim
        s = s * s * (3 - 2 * s)
        sp = PositionNedYaw(bas[0] + (son[0] - bas[0]) * s, bas[1] + (son[1] - bas[1]) * s,
                            bas[2] + (son[2] - bas[2]) * s, bas[3] + dyaw * s)
        await drone.offboard.set_position_ned(sp)
        await uyu(1.0 / SETPOINT_HZ)
    return (son[0], son[1], son[2], bas[3] + dyaw)


async def bekle_havada(drone, nokta, sn):
    for _ in range(int(sn * SETPOINT_HZ)):
        await drone.offboard.set_position_ned(PositionNedYaw(*nokta))
        await uyu(1.0 / SETPOINT_HZ)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilgi", required=True)
    ap.add_argument("--kayit", required=True)
    ap.add_argument("--url", default="udpin://0.0.0.0:14540")
    a = ap.parse_args()
    global SAAT
    SAAT = SimSaati()
    bilgi = json.load(open(a.bilgi))
    kayit = []

    drone = System()
    await drone.connect(system_address=a.url)
    await bekle_baglanti(drone)
    print("PX4 baglandi", flush=True)
    for ad, deger in [("COM_RCL_EXCEPT", 4), ("NAV_DLL_ACT", 0), ("NAV_RCL_ACT", 0),
                      ("COM_DISARM_LAND", 2.0)]:
        try:
            if isinstance(deger, float):
                await drone.param.set_param_float(ad, deger)
            else:
                await drone.param.set_param_int(ad, deger)
        except Exception as e:  # parametre yoksa devam
            print("parametre", ad, e)
    await bekle_saglik(drone)
    print("konum hazir", flush=True)

    n0, e0, d0 = await konum_ned(drone)
    z0 = 0.0  # kalkis yuksekligi referansi: drone sarj istasyonunun uzerinde
    yaw0 = 0.0
    async for att in drone.telemetry.attitude_euler():
        yaw0 = att.yaw_deg
        break

    await drone.action.arm()
    kayit.append({"t": time.time(), "olay": "arm"})
    simdi = (n0, e0, d0, yaw0)
    await drone.offboard.set_position_ned(PositionNedYaw(*simdi))
    try:
        await drone.offboard.start()
    except OffboardError as e:
        print("offboard baslatilamadi:", e)
        await drone.action.disarm()
        return
    print("kalkis", flush=True)
    kalkis = (n0, e0, d0 - 1.3, yaw0)
    simdi = await git(drone, simdi, kalkis, kayit, "kalkis")
    await bekle_havada(drone, simdi, 1.0)

    for (x, y, z, yaw, ad) in gorus_noktalari(bilgi):
        N, E, D = enu_to_ned(x, y, z, z0)
        hedef = (N, E, D, yaw_ned_deg(yaw))
        print(f"-> {ad}: N={N:.2f} E={E:.2f} irtifa={z:.2f}", flush=True)
        simdi = await git(drone, simdi, hedef, kayit, ad)
        kayit.append({"t": time.time(), "olay": f"bak:{ad}"})
        await bekle_havada(drone, simdi, BEKLE_SN)

    print("istasyona donus", flush=True)
    ustu = (n0, e0, d0 - 1.2, simdi[3])
    simdi = await git(drone, simdi, ustu, kayit, "donus")
    alcal = (n0, e0, d0 - 0.4, simdi[3])
    simdi = await git(drone, simdi, alcal, kayit, "alcalma")
    await bekle_havada(drone, simdi, 1.0)
    kayit.append({"t": time.time(), "olay": "inis"})
    await drone.offboard.stop()
    await drone.action.land()
    bas = time.time()
    async for inair in drone.telemetry.in_air():
        if not inair or time.time() - bas > 20:
            break
    await uyu(2.0)
    son = await konum_ned(drone)
    kayit.append({"t": time.time(), "olay": "indi", "inis_hatasi_m": math.dist(son[:2], (n0, e0))})
    print(f"indi; istasyona uzaklik {math.dist(son[:2], (n0, e0)):.2f} m", flush=True)
    try:
        await drone.action.disarm()
    except Exception:
        pass
    json.dump(kayit, open(a.kayit, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
