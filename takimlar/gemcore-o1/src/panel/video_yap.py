#!/usr/bin/env python3
"""Panel KAYIT tusunun klasorunden (kayitlar/video_<tarih>/) mp4 yapar: yalniz panel (eski klasorde _k varsa sol kamera + sag panel).

2026-12-17. Kart videoyu kodlamaz; her cizimde NNNNNN_k.jpg (kamera) + NNNNNN_p.jpg (panel) ve zaman.txt
("n unix_zaman") yazar. Burada her kare bir sonraki kareye kadar ekranda kalir -> video suresi gercek sure.
Yalniz ffmpeg gerekir (laptopta). Kullanim:
    python3 video_yap.py <video_klasoru> [cikis.mp4]
"""
import os
import subprocess
import sys
import tempfile

YUKSEKLIK = 720   # panel kayitta 640x360 -> 1280x720 (YouTube HD); eski yan yana kayitlar da bu yukseklikte


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    klasor = os.path.abspath(sys.argv[1])
    cikis = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else klasor.rstrip("/") + ".mp4"
    kareler = []
    with open(os.path.join(klasor, "zaman.txt")) as f:
        for satir in f:
            p = satir.split()
            if len(p) >= 2 and os.path.exists(os.path.join(klasor, f"{int(p[0]):06d}_p.jpg")):
                kareler.append((int(p[0]), float(p[1])))
    if len(kareler) < 2:
        sys.exit(f"{klasor}: en az 2 kare gerekli, {len(kareler)} var")
    sure = kareler[-1][1] - kareler[0][1]
    # 2026-12-17: kamera JPEG'i artik varsayilan yazilmiyor -> yalniz panel (tek goruntu). Eski klasorlerde _k varsa yan yana.
    hepsi_k = all(os.path.exists(os.path.join(klasor, f"{n:06d}_k.jpg")) for n, _ in kareler)
    harfler = "kp" if hepsi_k else "p"
    with tempfile.TemporaryDirectory() as gec:
        listeler = []
        for h in harfler:
            yol = os.path.join(gec, h + ".txt")
            with open(yol, "w") as f:
                for i, (n, t) in enumerate(kareler):
                    f.write(f"file '{os.path.join(klasor, f'{n:06d}_{h}.jpg')}'\n")
                    if i + 1 < len(kareler):
                        f.write(f"duration {kareler[i + 1][1] - t:.3f}\n")
                f.write(f"file '{os.path.join(klasor, f'{kareler[-1][0]:06d}_{h}.jpg')}'\n")  # concat: son sure icin
            listeler.append(yol)
        # Iki yari da YUKSEKLIK'e olceklenir, yan yana; 30 kare/sn sabit (YouTube), H.264.
        girdiler = []
        for yol in listeler:
            girdiler += ["-f", "concat", "-safe", "0", "-i", yol]
        if hepsi_k:
            filtre = (f"[0:v]scale=-2:{YUKSEKLIK},setsar=1[k];[1:v]scale=-2:{YUKSEKLIK},setsar=1[p];"
                      "[k][p]hstack=inputs=2,fps=30,format=yuv420p[v]")
        else:
            filtre = f"[0:v]scale=-2:{YUKSEKLIK}:flags=lanczos,setsar=1,fps=30,format=yuv420p[v]"
        komut = ["ffmpeg", "-y", "-loglevel", "error", *girdiler, "-filter_complex", filtre, "-map", "[v]", "-c:v", "libx264", "-crf", "20", "-preset", "medium", cikis]
        subprocess.run(komut, check=True)
    print(f"{cikis}: {len(kareler)} kare, {sure:.1f} sn (ortalama {(len(kareler) - 1) / sure:.1f} kare/sn)")


if __name__ == "__main__":
    main()
