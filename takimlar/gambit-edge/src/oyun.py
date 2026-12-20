"""Oyun mantığı: okunan tahtadan geçerli hamleyi bulma ve Stockfish ile karşılık/antrenör.

Hamle tespiti: önceki pozisyondaki her geçerli hamle (ve "hamle yok") için ortaya çıkacak
tahta, modelin 64 karedeki olasılıklarıyla puanlanır ve en yüksek puanlı seçilir. Bu sayede tek
tük yanlış okunan kare yanlış hamleye yol açmaz.

Puan katmanlıdır: her kare için log P(boş/dolu) + a_renk * log P(renk | dolu) + a_tur * log P(tür | renk).
Model boş/dolu ayrımında çok güvenilir, taş türünde daha az; bu yüzden tür bilgisi düşük
ağırlıkla katılır. Çoğu hamle zaten yalnızca hangi karenin boşaldığı/dolduğundan bellidir;
tür yalnızca terfi gibi aynı karelere giden adayları ayırmak için gerekir.
"""
from __future__ import annotations

import shutil

import chess
import chess.engine
import numpy as np

from tahta import SEMBOL_SINIF, SINIFLAR, kare_adi

SINIF_NO = {s: i for i, s in enumerate(SINIFLAR)}
KARE_SIRASI = [chess.parse_square(kare_adi(i)) for i in range(64)]  # kesit sırası → python-chess karesi


def tahta_etiketleri(board: chess.Board) -> np.ndarray:
    """python-chess tahtası → kesit sırasıyla 64 sınıf numarası."""
    out = np.zeros(64, dtype=np.int64)
    for i, kare in enumerate(KARE_SIRASI):
        p = board.piece_at(kare)
        out[i] = SINIF_NO[SEMBOL_SINIF[p.symbol()]] if p else 0
    return out


BEYAZ = np.array([1 <= i <= 6 for i in range(len(SINIFLAR))])
SIYAH = np.array([i >= 7 for i in range(len(SINIFLAR))])
AGIRLIK = (1.0, 0.3)  # (renk, tür) katmanlarının ağırlığı; (1, 1) düz log olasılığa eşittir


def puan(olasilik: np.ndarray, etiketler: np.ndarray, agirlik: tuple[float, float] = AGIRLIK) -> float:
    e = 1e-6
    p = olasilik
    bos = p[:, 0]
    pb, ps = p[:, BEYAZ].sum(1), p[:, SIYAH].sum(1)
    dolu = etiketler != 0
    beyaz = BEYAZ[etiketler]
    t = np.log(np.where(dolu, 1 - bos, bos) + e)
    renk = np.where(beyaz, pb, ps)
    t += dolu * agirlik[0] * np.log(renk / (pb + ps + e) + e)
    t += dolu * agirlik[1] * np.log(p[np.arange(64), etiketler] / (renk + e) + e)
    return float(t.sum())


def hamle_bul(board: chess.Board, olasilik: np.ndarray, esik: float = 3.0, agirlik: tuple[float, float] = AGIRLIK):
    """Okunan olasılıklarla en uyumlu hamleyi döndürür.

    Dönüş: (hamle ya da None, güven farkı). Hamle yoksa ya da en iyi aday "hamle yok"
    adayından `esik` kadar iyi değilse None döner (el tahtada, taş yarım konmuş vb.).
    """
    sabit = puan(olasilik, tahta_etiketleri(board), agirlik)
    adaylar = []
    for m in board.legal_moves:
        board.push(m)
        adaylar.append((puan(olasilik, tahta_etiketleri(board), agirlik), m))
        board.pop()
    if not adaylar:
        return None, 0.0
    adaylar.sort(key=lambda x: x[0], reverse=True)
    en_iyi, hamle = adaylar[0]
    ikinci = adaylar[1][0] if len(adaylar) > 1 else sabit
    if en_iyi - sabit < esik:
        return None, en_iyi - sabit
    return hamle, en_iyi - max(ikinci, sabit)


def okunan_tahta_tutarli(board: chess.Board, olasilik: np.ndarray) -> float:
    """Okumanın mevcut pozisyona ortalama uyumu (0-1): kamera kaydı/kalibrasyon kontrolü için."""
    e = tahta_etiketleri(board)
    return float(olasilik[np.arange(64), e].mean())


class Motor:
    """Stockfish (UCI). Kartta apt paketi: /usr/games/stockfish."""

    def __init__(self, yol: str | None = None, sure: float = 0.5, seviye: int | None = None):
        yol = yol or shutil.which("stockfish") or "/usr/games/stockfish"
        self.motor = chess.engine.SimpleEngine.popen_uci(yol)
        if seviye is not None:
            self.motor.configure({"Skill Level": seviye})
        self.sure = sure

    def hamle(self, board: chess.Board) -> chess.Move:
        return self.motor.play(board, chess.engine.Limit(time=self.sure)).move

    def degerlendir(self, board: chess.Board) -> tuple[int, chess.Move | None]:
        """Sıradaki taraf açısından santipiyon (mat: ±100000) ve en iyi hamle."""
        info = self.motor.analyse(board, chess.engine.Limit(time=self.sure))
        cp = info["score"].relative.score(mate_score=100000)
        pv = info.get("pv") or [None]
        return cp, pv[0]

    def antrenor(self, onceki: chess.Board, hamle: chess.Move) -> dict:
        """Oynanan hamleyi en iyi hamleyle karşılaştırır. Kayıp (santipiyon) ve etiket döner."""
        cp_once, en_iyi = self.degerlendir(onceki)
        sonra = onceki.copy()
        sonra.push(hamle)
        cp_sonra, _ = self.degerlendir(sonra)
        kayip = max(0, cp_once + cp_sonra)  # sonra rakip açısından; işaret çevrilir
        etiket = "iyi" if kayip < 50 else "kusurlu" if kayip < 120 else "hata" if kayip < 300 else "büyük hata"
        return {"kayip": kayip, "etiket": etiket, "en_iyi": onceki.san(en_iyi) if en_iyi else None}

    def kapat(self):
        self.motor.quit()
