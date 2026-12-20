"""Fiziksel T3 Gemstone O1 3 turlu olcum kaniti icin bagimsiz dogrulama (diske yazmaz)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import unittest

from sonuc_kontrolu import ROOT, check, compare_reports

O1_DIR = ROOT / "docs" / "olcum-o1"
PC_DIR = ROOT / "docs" / "olcum-pc"

EXPECTED_COMMIT = "faba859e27167758a2bd3c991be954a04c5dd67e"
EXPECTED_FILES = (
    "cpu/sonuc.json",
    "cpu/ayrinti.json",
    "tidl/sonuc.json",
    "tidl/ayrinti.json",
    "resmi/sonuc.json",
    "resmi/ayrinti.json",
    "turlar/tur1-cpu-sonuc.json",
    "turlar/tur1-tidl-sonuc.json",
    "turlar/tur1-resmi-sonuc.json",
    "turlar/tur2-cpu-sonuc.json",
    "turlar/tur2-tidl-sonuc.json",
    "turlar/tur2-resmi-sonuc.json",
    "turlar/tur3-cpu-sonuc.json",
    "turlar/tur3-tidl-sonuc.json",
    "turlar/tur3-resmi-sonuc.json",
)
FORBIDDEN_KEYS = frozenset({"makine", "hostname", "host", "ip", "kullanici", "user"})
FORBIDDEN_PATTERNS = (
    re.compile(r"\bo1-\d+\b", re.IGNORECASE),
    re.compile(r"/[h]ome/[a-z]", re.IGNORECASE),
    re.compile(r"[a-z]:[/\\][u]sers[/\\]", re.IGNORECASE),
    re.compile(r"BEGIN\s+(?:[A-Z]+\s+)?PRIVATE\s+KEY"),
    re.compile(r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
)


def _require_finite(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Sayisal olmayan deger ({label}): {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"Sonlu olmayan sayi ({label}): {val!r}")
    return out


def _check_close(a: object, b: object, label: str) -> None:
    fa = _require_finite(a, f"{label}.a")
    fb = _require_finite(b, f"{label}.b")
    if not math.isclose(fa, fb, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Sayisal uyumsuzluk ({label}): {fa} != {fb}")


def _scan_privacy(obj: object, path: str = "ozet") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"Gizlilik ihlali — yasak anahtar ({path}.{k})")
            _scan_privacy(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _scan_privacy(item, f"{path}[{idx}]")
    elif isinstance(obj, str):
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(obj):
                raise ValueError(f"Gizlilik ihlali — yasak desen ({path})")


def verify_olcum_o1_data(
    ozet: dict,
    files_bytes: dict[str, bytes],
    *,
    pc_dir: Path = PC_DIR,
    o1_dir: Path = O1_DIR,
    root: Path = ROOT,
) -> dict:
    """Saf bellek ici O1 3-tur tutarlilik, parite, medyan ve gizlilik dogrulamasi."""
    _scan_privacy(ozet, "ozet")

    if ozet.get("fiziksel_o1") is not True:
        raise ValueError("fiziksel_o1 True olmali.")
    if ozet.get("tur_sayisi") != 3 or ozet.get("ornek_sayisi_tur_basina") != 288 or ozet.get("goz_sayisi_tur_basina") != 3456:
        raise ValueError("Tur/ornek/goz sayilari beklenen 3/288/3456 degil.")

    # 1. File presence, SHA256, and privacy scan on raw files
    sha_map = ozet.get("dosya_sha256")
    if not isinstance(sha_map, dict) or set(sha_map.keys()) != set(EXPECTED_FILES):
        raise ValueError("dosya_sha256 beklenen 15 dosya ile uyusmuyor.")
    for rel in EXPECTED_FILES:
        raw = files_bytes.get(rel)
        if raw is None:
            raise ValueError(f"Eksik kanit dosyasi: {rel}")
        actual = hashlib.sha256(raw).hexdigest()
        if actual != sha_map[rel]:
            raise ValueError(f"Dosya SHA256 uyusmuyor: {rel}")
        text = raw.decode("utf-8")
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(text):
                raise ValueError(f"Ham dosyada yasak gizlilik deseni: {rel}")

    # Representative tur2 byte-equality
    for kind in ("cpu", "tidl", "resmi"):
        if files_bytes[f"{kind}/sonuc.json"] != files_bytes[f"turlar/tur2-{kind}-sonuc.json"]:
            raise ValueError(f"Temsili {kind}/sonuc.json tur2 ile birebir degil.")

    # 2. Source commit, model/test SHA256, hardware, and caveats
    ks = ozet.get("kaynak_surum", {})
    if ks.get("commit") != EXPECTED_COMMIT or ks.get("commit_disi_degisiklik") is not False:
        raise ValueError("Kaynak commit temiz faba859 degil.")
    model_sha = hashlib.sha256((root / "model" / "yerli-yerinde.onnx").read_bytes()).hexdigest()
    pc_ayr = json.loads((pc_dir / "ayrinti.json").read_text(encoding="utf-8"))
    if ks.get("model_sha256") != model_sha or ks.get("test_sha256") != pc_ayr["test_sha256"]:
        raise ValueError("model_sha256 veya test_sha256 depo ile uyusmuyor.")

    don = ozet.get("donanim_ve_ortam", {})
    if (
        don.get("sistem") != "Linux"
        or don.get("mimari") != "aarch64"
        or don.get("soc") != "j722s"
        or don.get("kart_teyitli") is not True
        or "TIDLExecutionProvider" not in don.get("saglayicilar", [])
    ):
        raise ValueError("Donanim/saglayici alanlari fiziksel O1 ile uyusmuyor.")
    if don.get("paket") != {"alt_grafik": 1, "atanan_dugum": 16, "toplam_dugum": 16, "bit": 16}:
        raise ValueError("TIDL paket ozeti beklenen 16/16 INT16 tek alt grafik degil.")

    sinir = ozet.get("kapsam_ve_sinirlar", {})
    required_flags = {
        "seri_turlar": True,
        "zorunlu_soguma": False,
        "sicaklik_kaydi": False,
        "guc_olcumu": False,
        "ayni_288_cift_tekrari": True,
        "yerel_resmi_betik_juri_karari_degil": True,
        "canli_kamera_veya_video_yok": True,
    }
    for flag, expected in required_flags.items():
        if sinir.get(flag) is not expected:
            raise ValueError(f"Kapsam/sinir bayragi gecersiz ({flag}): {sinir.get(flag)!r}")

    # 3. 3456-cell parity via sonuc_kontrolu
    parity_pairs = (
        ("pc_vs_cpu", pc_dir, o1_dir / "cpu", "OpenCV CPU"),
        ("pc_vs_tidl", pc_dir, o1_dir / "tidl", "TIDL EP"),
        ("pc_vs_resmi", pc_dir, o1_dir / "resmi", "TIDL EP"),
        ("cpu_vs_tidl", o1_dir / "cpu", o1_dir / "tidl", "TIDL EP"),
        ("tidl_vs_resmi", o1_dir / "tidl", o1_dir / "resmi", "TIDL EP"),
    )
    for label, ref_d, cand_d, motor in parity_pairs:
        rep = compare_reports(ref_d, cand_d, motor, root=root)
        if rep["degisen_goz"] != 0 or rep["cift"] != 288:
            raise ValueError(f"3456-goz paritesi bozuldu ({label}): {rep['degisen_goz']}")

    # Also verify each ayrinti.json in files_bytes matches disk predictions (for in-memory mutation tests)
    pc_pred, _ = check(pc_dir, "OpenCV CPU", root=root)
    for kind in ("cpu", "tidl", "resmi"):
        ayr = json.loads(files_bytes[f"{kind}/ayrinti.json"].decode("utf-8"))
        if ayr.get("tahminler") != pc_pred:
            raise ValueError(f"Bellek ici {kind}/ayrinti.json tahminleri PC ile uyusmuyor.")

    # 4. Per-round consistency & median/range recomputation
    turlar = ozet.get("turlar", {})
    if list(turlar.keys()) != ["tur1", "tur2", "tur3"]:
        raise ValueError("turlar tam olarak tur1, tur2, tur3 olmali.")

    series: dict[str, list[float]] = {
        "cpu_gecikme_ort_ms": [],
        "cpu_gecikme_p95_ms": [],
        "cpu_fps": [],
        "tidl_gecikme_ort_ms": [],
        "tidl_gecikme_p95_ms": [],
        "tidl_fps": [],
        "tidl_hizlanma_cpu_orani": [],
        "resmi_gecikme_ort_ms": [],
        "resmi_gecikme_p95_ms": [],
        "resmi_fps": [],
        "resmi_kurulum_sn": [],
        "resmi_calistirma_sn": [],
    }

    pc_sonuc = json.loads((pc_dir / "sonuc.json").read_text(encoding="utf-8"))
    for tname in ("tur1", "tur2", "tur3"):
        tdata = turlar[tname]
        rmeta = tdata.get("resmi_meta", {})
        if (
            rmeta.get("durum") != "basarili"
            or rmeta.get("internetsiz") is not True
            or rmeta.get("commit") != EXPECTED_COMMIT
            or rmeta.get("commit_disi_degisiklik") is not False
        ):
            raise ValueError(f"{tname} resmi_meta gecersiz.")

        for kind in ("cpu", "tidl", "resmi"):
            rel = f"turlar/{tname}-{kind}-sonuc.json"
            raw_s = json.loads(files_bytes[rel].decode("utf-8"))
            entry = tdata[kind]
            if entry.get("dosya") != rel:
                raise ValueError(f"{tname}.{kind}.dosya uyusmuyor.")
            _check_close(entry["gecikme_ort_ms"], raw_s["gecikme_ort_ms"], f"{tname}.{kind}.ort")
            _check_close(entry["gecikme_p95_ms"], raw_s["gecikme_p95_ms"], f"{tname}.{kind}.p95")
            _check_close(entry["fps"], raw_s["fps"], f"{tname}.{kind}.fps")
            _check_close(entry["hata_makro_f1"], raw_s["metrik_degeri"], f"{tname}.{kind}.f1")
            _check_close(raw_s["metrik_degeri"], pc_sonuc["metrik_degeri"], f"{tname}.{kind}.f1_vs_pc")
            if raw_s["ornek_sayisi"] != 288 or raw_s["ek_metrikler"]["kacan_kit"] != 3 or raw_s["ek_metrikler"]["yanlis_alarm"] != 0:
                raise ValueError(f"{tname}.{kind} dogruluk sayilari uyusmuyor.")

        speedup = tdata["cpu"]["gecikme_ort_ms"] / tdata["tidl"]["gecikme_ort_ms"]
        _check_close(tdata["tidl_hizlanma_cpu_orani"], speedup, f"{tname}.speedup")

        series["cpu_gecikme_ort_ms"].append(tdata["cpu"]["gecikme_ort_ms"])
        series["cpu_gecikme_p95_ms"].append(tdata["cpu"]["gecikme_p95_ms"])
        series["cpu_fps"].append(tdata["cpu"]["fps"])
        series["tidl_gecikme_ort_ms"].append(tdata["tidl"]["gecikme_ort_ms"])
        series["tidl_gecikme_p95_ms"].append(tdata["tidl"]["gecikme_p95_ms"])
        series["tidl_fps"].append(tdata["tidl"]["fps"])
        series["tidl_hizlanma_cpu_orani"].append(speedup)
        series["resmi_gecikme_ort_ms"].append(tdata["resmi"]["gecikme_ort_ms"])
        series["resmi_gecikme_p95_ms"].append(tdata["resmi"]["gecikme_p95_ms"])
        series["resmi_fps"].append(tdata["resmi"]["fps"])
        series["resmi_kurulum_sn"].append(_require_finite(rmeta["kurulum_sn"], f"{tname}.kurulum_sn"))
        series["resmi_calistirma_sn"].append(_require_finite(rmeta["calistirma_sn"], f"{tname}.calistirma_sn"))

    med = ozet.get("medyan_ve_aralik", {})
    for key, vals in series.items():
        if key not in med:
            raise ValueError(f"medyan_ve_aralik eksik anahtar: {key}")
        _check_close(med[key]["medyan"], statistics.median(vals), f"med.{key}.medyan")
        _check_close(med[key]["min"], min(vals), f"med.{key}.min")
        _check_close(med[key]["maks"], max(vals), f"med.{key}.maks")

    return {
        "turlar": 3,
        "goz_farki": 0,
        "cpu_ort_medyan_ms": med["cpu_gecikme_ort_ms"]["medyan"],
        "tidl_ort_medyan_ms": med["tidl_gecikme_ort_ms"]["medyan"],
        "resmi_ort_medyan_ms": med["resmi_gecikme_ort_ms"]["medyan"],
        "speedup_medyan": med["tidl_hizlanma_cpu_orani"]["medyan"],
    }


def verify_olcum_o1(o1_dir: Path = O1_DIR, pc_dir: Path = PC_DIR, root: Path = ROOT) -> dict:
    ozet_path = o1_dir / "ozet.json"
    if not ozet_path.is_file():
        raise ValueError(f"Ozet dosyasi eksik: {ozet_path}")
    ozet = json.loads(ozet_path.read_text(encoding="utf-8"))
    files_bytes: dict[str, bytes] = {}
    for rel in EXPECTED_FILES:
        p = o1_dir / rel
        if not p.is_file():
            raise ValueError(f"Eksik O1 kanit dosyasi: {p}")
        files_bytes[rel] = p.read_bytes()
    return verify_olcum_o1_data(ozet, files_bytes, pc_dir=pc_dir, o1_dir=o1_dir, root=root)


class OlcumO1DenetimTests(unittest.TestCase):
    def test_o1_3tur_kaniti_dogrula(self):
        res = verify_olcum_o1()
        self.assertEqual(res["turlar"], 3)
        self.assertEqual(res["goz_farki"], 0)
        self.assertGreater(res["speedup_medyan"], 1.45)

    def test_bellek_ici_bozulmalar_reddedilir(self):
        ozet_orig = json.loads((O1_DIR / "ozet.json").read_text(encoding="utf-8"))
        files_orig = {rel: (O1_DIR / rel).read_bytes() for rel in EXPECTED_FILES}
        verify_olcum_o1_data(ozet_orig, files_orig)

        cases = []
        # 1. Flip one cell prediction in tidl/ayrinti.json (and update sha256 to isolate parity check)
        o1 = copy.deepcopy(ozet_orig)
        f1 = dict(files_orig)
        ayr = json.loads(f1["tidl/ayrinti.json"].decode("utf-8"))
        first_k = next(iter(ayr["tahminler"]))
        ayr["tahminler"][first_k][0] = (ayr["tahminler"][first_k][0] + 1) % 4
        b1 = json.dumps(ayr, ensure_ascii=False).encode("utf-8")
        f1["tidl/ayrinti.json"] = b1
        o1["dosya_sha256"]["tidl/ayrinti.json"] = hashlib.sha256(b1).hexdigest()
        cases.append(("flipped_cell", o1, f1))

        # 2. Median mismatch
        o2 = copy.deepcopy(ozet_orig)
        o2["medyan_ve_aralik"]["tidl_gecikme_ort_ms"]["medyan"] += 1.0
        cases.append(("median_mismatch", o2, files_orig))

        # 3. internetsiz=False
        o3 = copy.deepcopy(ozet_orig)
        o3["turlar"]["tur2"]["resmi_meta"]["internetsiz"] = False
        cases.append(("not_offline", o3, files_orig))

        # 4. Dirty commit
        o4 = copy.deepcopy(ozet_orig)
        o4["kaynak_surum"]["commit_disi_degisiklik"] = True
        cases.append(("dirty_commit", o4, files_orig))

        # 5. Forbidden privacy key
        o5 = copy.deepcopy(ozet_orig)
        o5["donanim_ve_ortam"]["makine"] = "test-box"
        cases.append(("privacy_key", o5, files_orig))

        # 6. Bad SHA256
        o6 = copy.deepcopy(ozet_orig)
        o6["dosya_sha256"]["cpu/sonuc.json"] = "0" * 64
        cases.append(("bad_sha256", o6, files_orig))

        # 7. False live-video claim
        o7 = copy.deepcopy(ozet_orig)
        o7["kapsam_ve_sinirlar"]["canli_kamera_veya_video_yok"] = False
        cases.append(("live_video_flag", o7, files_orig))

        for name, oz_arg, fl_arg in cases:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    verify_olcum_o1_data(oz_arg, fl_arg)


if __name__ == "__main__":
    unittest.main()
