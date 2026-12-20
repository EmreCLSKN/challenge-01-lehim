#!/usr/bin/env python3
"""Gerçek saha fotoğraf çiftini hizalayıp src/evaluate.py biçiminde yerel özel klasöre kaydeder.

Uyarı: Yalnızca izinli, kişisel veri veya yüz içermeyen masaüstü kareleri kullanın.
Yalnızca core.align ile kırpılıp düzeltilmiş 12 gözlü altlık bölgesi kaydedilir.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import cv2
import numpy as np

TRAINING_DIR = Path(__file__).resolve().parent
ROOT = TRAINING_DIR.parent
REPO_ROOT = ROOT.parent.parent

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from core import GRID, STATES, align  # noqa: E402

SAMPLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PROTECTED_UNDER_ROOT = (
    "test-seti",
    "src",
    "model",
    "training",
    "docs",
    "tests",
    ".agy-bridge",
    ".git",
)
PROTECTED_UNDER_REPO = ("olcum", "sablon", ".git")


def parse_labels(items: list[str]) -> list[int]:
    """SLOT=STATE listesini GRID sırasına göre 12 elemanlı [0..3] vektörüne çevirir."""
    values = [0] * len(GRID)
    seen: set[str] = set()
    for raw in items:
        if "=" not in raw:
            raise ValueError(
                f"Geçersiz etiket biçimi: '{raw}'. Beklenen biçim: A2=missing"
            )
        slot_raw, state_raw = raw.split("=", 1)
        slot = slot_raw.strip().upper()
        state = state_raw.strip().lower()
        if slot not in GRID:
            raise ValueError(
                f"Geçersiz göz koordinatı: '{slot_raw}'. Geçerli gözler: {', '.join(GRID)}"
            )
        if state not in STATES:
            raise ValueError(
                f"Geçersiz etiket durumu: '{state_raw}'. Geçerli durumlar: {', '.join(STATES)}"
            )
        if slot in seen:
            raise ValueError(f"Aynı göz için birden fazla etiket verilemez: '{slot}'.")
        seen.add(slot)
        values[GRID.index(slot)] = STATES.index(state)
    return values


def validate_sample_id(sample_id: str) -> str:
    if not SAMPLE_ID_RE.match(sample_id):
        raise ValueError(
            "Geçersiz --id değeri. Yalnızca küçük harf, rakam, tire (-) ve alt çizgi (_) "
            "kullanın (ör. ilk01)."
        )
    return sample_id


def validate_output_dir(out_dir: Path) -> Path:
    if out_dir.is_symlink():
        raise ValueError("Çıktı yolu sembolik bağlantı olamaz.")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"Çıktı yolu bir klasör değil: {out_dir}")

    resolved = out_dir.resolve()
    root_res = ROOT.resolve()
    takimlar_res = root_res.parent
    repo_res = REPO_ROOT.resolve()

    if resolved in (root_res, takimlar_res, repo_res) or resolved in root_res.parents:
        raise ValueError(
            "Çıktı klasörü proje kökü veya üst klasörü olamaz; ayrı bir yerel özel klasör verin "
            "(ör. --out saha-ozel)."
        )

    protected = [root_res / name for name in PROTECTED_UNDER_ROOT]
    protected.extend(repo_res / name for name in PROTECTED_UNDER_REPO)
    for guard in protected:
        guard_res = guard.resolve()
        if resolved == guard_res or guard_res in resolved.parents:
            raise ValueError(
                f"Korunan proje klasörüne yazılamaz ({guard.name}). "
                "test-seti dahil proje dosyaları ezilemez."
            )
    return resolved


def read_image(path: Path, label: str) -> np.ndarray:
    if path.is_symlink():
        raise ValueError(f"{label} sembolik bağlantı olamaz: {path}")
    if not path.is_file():
        raise ValueError(f"{label} dosyası bulunamadı: {path}")
    from core import read_bgr
    img = read_bgr(path)
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{label} geçerli bir renkli görüntü olarak okunamadı: {path}")
    return img


def save_pair(
    ref_path: Path,
    now_path: Path,
    labels: list[str],
    sample_id: str,
    out_dir: Path,
) -> tuple[Path, Path]:
    sid = validate_sample_id(sample_id)
    vec = parse_labels(labels)
    out_res = validate_output_dir(out_dir)

    ref_bgr = read_image(ref_path, "Referans fotoğraf")
    now_bgr = read_image(now_path, "Deneme fotoğrafı")

    try:
        ref_aligned = align(ref_bgr)
    except ValueError as exc:
        raise ValueError(f"Referans fotoğraf hizalanamadı: {exc}") from exc
    try:
        now_aligned = align(now_bgr)
    except ValueError as exc:
        raise ValueError(f"Deneme fotoğrafı hizalanamadı: {exc}") from exc

    img_dir = out_res / "goruntuler"
    lbl_dir = out_res / "etiketler"
    classes_path = out_res / "siniflar.txt"

    for sub in (img_dir, lbl_dir, classes_path):
        if sub.is_symlink():
            raise ValueError(f"Çıktı içinde sembolik bağlantı kullanılamaz: {sub}")

    if classes_path.exists():
        existing = classes_path.read_text(encoding="utf-8").split()
        if existing != list(STATES):
            raise ValueError(
                f"Mevcut siniflar.txt uyumsuz: {classes_path}. Farklı bir --out klasörü seçin."
            )

    img_path = img_dir / f"{sid}.jpg"
    png_clash = img_dir / f"{sid}.png"
    lbl_path = lbl_dir / f"{sid}.txt"

    for target in (img_path, png_clash, lbl_path):
        target.resolve().relative_to(out_res)
        if target.exists() or target.is_symlink():
            raise FileExistsError(
                f"Bu örnek kimliği zaten mevcut ({sid}): {target}. "
                "Mevcut kayıtlar ezilmez; farklı bir --id seçin."
            )

    pair = np.hstack([ref_aligned, now_aligned])
    if pair.shape[1] * 3 != pair.shape[0] * 8:
        raise RuntimeError(f"Beklenmeyen yan yana görüntü boyutu: {pair.shape}")

    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    if not classes_path.exists():
        classes_path.write_text("\n".join(STATES) + "\n", encoding="utf-8")

    success, data = cv2.imencode(".jpg", pair, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not success:
        raise OSError(f"Hizalanmış görüntü yazılamadı: {img_path}")
    with img_path.open("xb") as stream:
        stream.write(data.tobytes())
    with lbl_path.open("x", encoding="utf-8") as stream:
        stream.write(" ".join(map(str, vec)) + "\n")
    return img_path, lbl_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "İki gerçek saha fotoğrafını core.align ile hizalayıp src/evaluate.py biçiminde "
            "yerel özel klasöre kaydeder. Yalnızca izinli, kişisel verisiz kareler kullanın."
        )
    )
    parser.add_argument("--ref", required=True, type=Path, help="Doğru diziliş referans fotoğrafı")
    parser.add_argument("--now", required=True, type=Path, help="Kontrol/deneme fotoğrafı")
    parser.add_argument(
        "--labels",
        nargs="*",
        default=[],
        help="Hatalı göz etiketleri (ör. A2=missing B1=wrong C2=extra); diğer gözler ok sayılır",
    )
    parser.add_argument(
        "--id",
        required=True,
        dest="sample_id",
        help="Benzersiz örnek kimliği (küçük harf, rakam, - ve _; ör. ilk01)",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Yerel özel çıktı klasörü (ör. saha-ozel; proje klasörleri korunur)",
    )
    args = parser.parse_args(argv)

    try:
        img_path, lbl_path = save_pair(
            ref_path=args.ref,
            now_path=args.now,
            labels=args.labels,
            sample_id=args.sample_id,
            out_dir=args.out,
        )
    except (ValueError, FileExistsError, OSError, RuntimeError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 1

    print(f"Kaydedildi: {img_path}")
    print(f"Etiketler : {lbl_path}")
    print(
        "Uyarı: Yalnızca izinli ve kişisel veri içermeyen kareler kullanın; "
        "bu yerel özel klasörü repoya veya dışarıya yayımlamayın."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
