#!/usr/bin/env python3
"""Kartta otomatik etiketli veri toplama: "rehberli oyun".

Başlangıç dizilişinden başlanır. Ekranda oynanacak hamle okla gösterilir; hamleyi tahtada yapıp
BOŞLUK'a basın, kare çekilir. Pozisyonun FEN'i bilindiği için 64 kare kendiliğinden etiketlenir.
Hamleler rastgele seçilir ama taş alma tercih edilir, böylece oyun ilerledikçe az taşlı
pozisyonlar da toplanır. Tuşlar:
    BOŞLUK  çek ve sonraki hamleye geç     c  aynı pozisyonu yeniden çek (ışığı/eli değiştirip)
    u       son hamleyi geri al              n  yeni oyun (başlangıç dizilişi)
    q       çık

Çıktı: <cikti>/<bolum>/<sinif>/<oturum>-<no>_<kare>.jpg  ve  <cikti>/<bolum>/ham/<oturum>-<no>.jpg/.json
Test seti için ayrı bir oturumda (farklı ışık, mümkünse farklı takım) --bolum test kullanın.

    python3 training/topla.py --kamera 0 --bolum train --cikti ~/veri/kendi
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import chess
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import kamera  # noqa: E402
import tahta  # noqa: E402


def hamle_sec(board: chess.Board, rng: random.Random) -> chess.Move | None:
    hamleler = list(board.legal_moves)
    if not hamleler:
        return None
    alanlar = [m for m in hamleler if board.is_capture(m)]
    if alanlar and rng.random() < 0.6:
        return rng.choice(alanlar)
    return rng.choice(hamleler)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamera", default="0")
    ap.add_argument("--cikti", type=Path, default=Path.home() / "veri" / "kendi")
    ap.add_argument("--bolum", default="train", choices=["train", "val", "test"])
    ap.add_argument("--oturum", default=time.strftime("o%m%d%H%M"))
    ap.add_argument("--tohum", type=int, default=None)
    a = ap.parse_args()

    rng = random.Random(a.tohum)
    koseler = kamera.kalibrasyon_oku()
    cap = kamera.kamera_ac(a.kamera)
    kok = a.cikti / a.bolum
    for s in tahta.SINIFLAR + ["ham"]:
        (kok / s).mkdir(parents=True, exist_ok=True)
    board = chess.Board()
    sonraki = hamle_sec(board, rng)
    no = len(list((kok / "ham").glob(f"{a.oturum}-*.json")))
    cv2.namedWindow("topla", cv2.WINDOW_NORMAL)

    def cek():
        nonlocal no
        img = kamera.kare_al(cap)
        ad = f"{a.oturum}-{no:04d}"
        cv2.imwrite(str(kok / "ham" / f"{ad}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (kok / "ham" / f"{ad}.json").write_text(json.dumps({"fen": board.fen(), "koseler": koseler.tolist()}))
        duz = tahta.duzlestir(img, koseler)
        for i, (kesit, sinif) in enumerate(zip(tahta.kare_kesitleri(duz), tahta.fen_etiketleri(board.fen()))):
            cv2.imwrite(str(kok / sinif / f"{ad}_{tahta.kare_adi(i)}.jpg"), kesit, [cv2.IMWRITE_JPEG_QUALITY, 92])
        no += 1
        print(f"çekildi {ad}: {board.fen()}", flush=True)

    while True:
        img = kamera.kare_al(cap, atla=0)
        ok = (chess.square_name(sonraki.from_square), chess.square_name(sonraki.to_square)) if sonraki else None
        dij = kamera.dijital_tahta(board.board_fen(), ok=ok)
        ekran = kamera.yan_yana(kamera.koseleri_ciz(img, koseler), dij)
        bilgi = [f"{a.bolum} | cekilen: {no} | hamle {board.fullmove_number}",
                 "Tahta sagdaki gibi mi? BOSLUK: cek ve devam | c: tekrar cek | u: geri | n: yeni | q: cik"]
        if sonraki:
            bilgi.append(f"Cekimden sonra oynanacak: {board.san(sonraki)}")
        kamera.yazi(ekran, bilgi, olcek=0.6)
        cv2.imshow("topla", ekran)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q"):
            break
        if k == ord("c"):
            cek()
        if k == ord(" "):
            cek()
            if sonraki:
                board.push(sonraki)
            if board.is_game_over() or len(board.piece_map()) < 4:
                board = chess.Board()
            sonraki = hamle_sec(board, rng)
        if k == ord("u") and board.move_stack:
            board.pop()
            sonraki = hamle_sec(board, rng)
        if k == ord("n"):
            board = chess.Board()
            sonraki = hamle_sec(board, rng)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
