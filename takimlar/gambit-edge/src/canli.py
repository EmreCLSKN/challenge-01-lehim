#!/usr/bin/env python3
"""Canlı uygulama: kamera → 64 kare (TIDL) → hamle tespiti → Stockfish → HDMI ekran.

Modlar:
    oyna      bilgisayara karşı (--renk ile sizin renginiz); motorun hamlesi okla gösterilir,
              siz tahtada yapınca oyun devam eder
    antrenor  iki kişi oynar; her hamle değerlendirilir, hata olursa en iyi hamle gösterilir
    kayit     yalnızca hamleleri okuyup PGN'e yazar
Her modda oyun kayitlar/<tarih>.pgn dosyasına yazılır. Tuşlar: u geri al, n yeni oyun, q çık.

    python3 src/canli.py --kamera 0 --mod oyna --renk beyaz
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import chess
import chess.pgn
import cv2
import numpy as np

import kamera
import tahta
from model import KareSiniflandirici
from oyun import Motor, hamle_bul, okunan_tahta_tutarli

KAYITLAR = Path(__file__).resolve().parent.parent / "kayitlar"


class Uygulama:
    def __init__(self, a):
        self.a = a
        self.model = KareSiniflandirici(cpu=a.cpu)
        self.koseler = kamera.kalibrasyon_oku()
        self.cap = kamera.kamera_ac(a.kamera)
        self.motor = Motor(sure=a.motor_suresi, seviye=a.seviye) if a.mod != "kayit" else None
        self.benim_rengim = chess.WHITE if a.renk == "beyaz" else chess.BLACK
        self.pgn_yolu = KAYITLAR / time.strftime("%Y%m%d-%H%M%S.pgn")
        self.yeni_oyun()

    def yeni_oyun(self):
        self.board = chess.Board()
        self.adaylar: deque = deque(maxlen=self.a.kararlilik)
        self.beklenen: chess.Move | None = None  # motorun tahtada yapılmasını beklediği hamle
        self.mesaj = ["Yeni oyun. Taslari baslangic dizilisine koyun."]
        self.son_hamle = None
        if self.a.mod == "oyna" and self.benim_rengim == chess.BLACK:
            self.motor_oynasin()

    def motor_oynasin(self):
        m = self.motor.hamle(self.board)
        self.beklenen = m
        self.mesaj = [f"Bilgisayar: {self.board.san(m)}  -> tahtada siz yapin"]

    def pgn_yaz(self):
        KAYITLAR.mkdir(exist_ok=True)
        oyun = chess.pgn.Game.from_board(self.board)
        oyun.headers["Event"] = f"gambit-edge {self.a.mod}"
        oyun.headers["Date"] = time.strftime("%Y.%m.%d")
        self.pgn_yolu.write_text(str(oyun) + "\n")

    def hamle_islendi(self, m: chess.Move):
        onceki = self.board.copy()
        san = self.board.san(m)
        self.board.push(m)
        self.son_hamle = m
        self.pgn_yaz()
        if self.beklenen is not None:
            if m == self.beklenen:
                self.mesaj = [f"Bilgisayar hamlesi yapildi: {san}. Sira sizde."]
            else:
                self.mesaj = [f"Beklenen {onceki.san(self.beklenen)} idi, {san} okundu! 'u' ile geri alin."]
            self.beklenen = None
            return
        self.mesaj = [f"Okunan hamle: {san}"]
        if self.a.mod == "antrenor" or (self.a.mod == "oyna" and self.a.ipucu):
            d = self.motor.antrenor(onceki, m)
            if d["etiket"] != "iyi":
                self.mesaj.append(f"{d['etiket'].upper()}: {d['kayip']} cp kayip. En iyisi: {d['en_iyi']}")
            else:
                self.mesaj.append("Iyi hamle.")
        if self.board.is_game_over():
            self.mesaj.append(f"Oyun bitti: {self.board.result()}")
            return
        if self.a.mod == "oyna" and self.board.turn != self.benim_rengim:
            self.motor_oynasin()

    def adim(self):
        img = kamera.kare_al(self.cap)
        t = time.perf_counter()
        duz = tahta.duzlestir(img, self.koseler)
        p = self.model.olasiliklar(tahta.kare_kesitleri(duz))
        sure = (time.perf_counter() - t) * 1000
        hamle, guven = hamle_bul(self.board, p)
        self.adaylar.append(hamle)
        # Aynı hamle art arda N karede okunursa kabul (el tahtadan çekilmiş, taş yerine oturmuş)
        if hamle is not None and len(self.adaylar) == self.adaylar.maxlen and all(h == hamle for h in self.adaylar):
            self.hamle_islendi(hamle)
            self.adaylar.clear()
        uyum = okunan_tahta_tutarli(self.board, p)
        okunan = tahta.etiketlerden_fen([tahta.SINIFLAR[i] for i in p.argmax(axis=1)])
        return img, okunan, sure, uyum

    def ciz(self, img, okunan, sure, uyum):
        ok = None
        if self.beklenen is not None:
            ok = (chess.square_name(self.beklenen.from_square), chess.square_name(self.beklenen.to_square))
        vurgu = [chess.square_name(self.son_hamle.from_square), chess.square_name(self.son_hamle.to_square)] \
            if self.son_hamle else None
        dij = kamera.dijital_tahta(self.board.board_fen(), ok=ok, vurgu=vurgu)
        kucuk = cv2.resize(kamera.dijital_tahta(okunan), (160, 160))
        sol = kamera.koseleri_ciz(img, self.koseler)
        ekran = kamera.yan_yana(sol, dij)
        ekran[-170:-10, 10:170] = kucuk
        sira = "Beyaz" if self.board.turn else "Siyah"
        kamera.yazi(ekran, [f"{self.a.mod} | sira: {sira} | {self.model.saglayici} {sure:.0f} ms/tahta | uyum {uyum:.2f}"]
                    + self.mesaj, olcek=0.65)
        return ekran

    def calistir(self):
        cv2.namedWindow("gambit-edge", cv2.WINDOW_NORMAL)
        if self.a.tam_ekran:
            cv2.setWindowProperty("gambit-edge", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        while True:
            cv2.imshow("gambit-edge", self.ciz(*self.adim()))
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("n"):
                self.yeni_oyun()
            if k == ord("u") and self.board.move_stack:
                self.board.pop()
                self.beklenen = None
                self.mesaj = ["Son hamle geri alindi."]
                self.adaylar.clear()
        self.cap.release()
        if self.motor:
            self.motor.kapat()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamera", default="0")
    ap.add_argument("--mod", default="oyna", choices=["oyna", "antrenor", "kayit"])
    ap.add_argument("--renk", default="beyaz", choices=["beyaz", "siyah"])
    ap.add_argument("--seviye", type=int, default=None, help="Stockfish Skill Level 0-20")
    ap.add_argument("--motor-suresi", type=float, default=0.5)
    ap.add_argument("--ipucu", action="store_true", help="oyna modunda da hamleleri değerlendir")
    ap.add_argument("--kararlilik", type=int, default=3, help="hamle kaç ardışık karede aynı okunmalı")
    ap.add_argument("--cpu", action="store_true", help="hızlandırıcı yerine CPU (karşılaştırma için)")
    ap.add_argument("--tam-ekran", action="store_true")
    Uygulama(ap.parse_args()).calistir()


if __name__ == "__main__":
    main()
