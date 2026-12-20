"""Kor sentetik kamera sinamasi ham JSON ve ozet tutarlilik denetimi (yalniz stdlib, diske yazmaz)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
KOR_DIR = ROOT / "docs" / "kor-kamera"
SCRIPT_PATH = ROOT / "training" / "kor_kamera_sinama.py"
MODEL_PATH = ROOT / "model" / "yerli-yerinde.onnx"
STATES = ("ok", "missing", "extra", "wrong")


def _require_sha256(path: Path, label: str) -> str:
    if not path.is_file():
        raise ValueError(f"Gerekli dosya eksik ({label}): {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_valid_sha256(val: object) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val.lower())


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
    if abs(fa - fb) > 1e-9:
        raise ValueError(f"Sayisal uyumsuzluk ({label}): {fa} != {fb}")


def _recompute_single(raw: dict) -> dict:
    pairs = raw.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 240:
        raise ValueError(f"Beklenen 240 cift, bulunan: {0 if not isinstance(pairs, list) else len(pairs)}")

    ids = [r["id"] for r in pairs]
    if len(set(ids)) != 240:
        raise ValueError("Yinelenen cift kimligi bulundu.")

    cm = [[0] * 4 for _ in range(4)]
    acc = 0
    exact = 0
    bad_kits = 0
    missed_kits = 0
    ok_kits = 0
    false_alarms = 0
    total_actions = 0
    wrong_ind = 0
    wrong_pairs = 0
    unresolved = 0
    compare_actions = 0
    scen_counts: dict[str, int] = {}

    for rec in pairs:
        sc = rec["scenario"]
        scen_counts[sc] = scen_counts.get(sc, 0) + 1
        if not rec["accepted"]:
            continue
        acc += 1
        truth = rec["truth"]
        pred = rec["pred"]
        dists = rec["distances"]
        if len(truth) != 12 or len(pred) != 12 or len(dists) != 12:
            raise ValueError(f"Gecersiz 12 goz vektoru: {rec['id']}")
        for d in dists:
            _require_finite(d, f"{rec['id']}.distance")
        for t, p in zip(truth, pred):
            if t not in (0, 1, 2, 3) or p not in (0, 1, 2, 3):
                raise ValueError(f"Gecersiz sinif etiketi: {rec['id']}")
            cm[int(t)][int(p)] += 1
        if truth == pred:
            exact += 1
        is_bad = any(t != 0 for t in truth)
        is_alarm = any(p != 0 for p in pred)
        if is_bad:
            bad_kits += 1
            if not is_alarm:
                missed_kits += 1
        else:
            ok_kits += 1
            if is_alarm:
                false_alarms += 1

        acts = rec["actions"]
        if not isinstance(acts, list):
            raise ValueError(f"Gecersiz eylem listesi: {rec['id']}")
        total_actions += len(acts)
        compare_actions += sum(1 for a in acts if "referansla karşılaştırın" in a)
        ae = rec["action_eval"]
        wrong_ind += int(ae["wrong_individual_actions"])
        if not ae["pair_action_correct"]:
            wrong_pairs += 1
        if not ae["resolved_to_ref"]:
            unresolved += 1

    f1 = []
    for k in range(4):
        tp = cm[k][k]
        row_s = sum(cm[k])
        col_s = sum(cm[r][k] for r in range(4))
        denom = row_s + col_s
        f1.append((2.0 * tp / denom) if denom > 0 else 0.0)

    total_cells = acc * 12
    correct_cells = sum(cm[k][k] for k in range(4))

    neg = raw.get("negative_controls")
    if not isinstance(neg, list) or len(neg) != 24:
        raise ValueError(f"Beklenen 24 olumsuz kontrol, bulunan: {0 if not isinstance(neg, list) else len(neg)}")
    neg_ids = [n["id"] for n in neg]
    if len(set(neg_ids)) != 24:
        raise ValueError("Yinelenen olumsuz kontrol kimligi bulundu.")
    neg_by_type: dict[str, tuple[int, int]] = {}
    for n in neg:
        nt = n["type"]
        rej_c, tot_c = neg_by_type.get(nt, (0, 0))
        neg_by_type[nt] = (rej_c + (1 if n["rejected"] else 0), tot_c + 1)

    return {
        "ids": ids,
        "neg_ids": neg_ids,
        "scen_counts": scen_counts,
        "toplam_cift": len(pairs),
        "kabul_edilen_cift": acc,
        "gecersiz_sahne_sayisi": len(pairs) - acc,
        "hata_makro_f1": sum(f1[1:]) / 3.0,
        "f1": dict(zip(STATES, f1)),
        "goz_dogruluk": (correct_cells / total_cells) if total_cells else 0.0,
        "tam_eslesme_sayisi": exact,
        "hatali_kit": bad_kits,
        "kacan_kit": missed_kits,
        "dogru_kit": ok_kits,
        "yanlis_alarm": false_alarms,
        "cm": cm,
        "total_actions": total_actions,
        "wrong_individual_actions": wrong_ind,
        "wrong_action_pairs": wrong_pairs,
        "unresolved_pairs": unresolved,
        "compare_actions": compare_actions,
        "neg_rejected": sum(1 for n in neg if n["rejected"]),
        "neg_by_type": {k: f"{r}/{t}" for k, (r, t) in neg_by_type.items()},
    }


def verify_kor_kamera_data(
    cpu: dict,
    tidl: dict,
    ozet: dict,
    file_shas: dict[str, str],
) -> dict:
    """Saf bellek ici dogrulama (diske yazmaz, hicbir SHA veya sayisal kontrolu atlamaz)."""
    if cpu.get("engine_name") != "OpenCV CPU" or tidl.get("engine_name") != "TIDL EP":
        raise ValueError(f"Beklenmeyen motor adlari: cpu={cpu.get('engine_name')}, tidl={tidl.get('engine_name')}")
    if cpu.get("engine_name") == tidl.get("engine_name"):
        raise ValueError("CPU ve TIDL motor adlari ayni olamaz.")

    uyari = str(ozet.get("uyari", "")).lower()
    if not uyari or "sentetik" not in uyari or "fiziksel" not in uyari:
        raise ValueError("Ozet uyarisi eksik veya sentetik/fiziksel sinirini belirtmiyor.")

    sha_block = ozet.get("sha256")
    if not isinstance(sha_block, dict):
        raise ValueError("ozet.json icinde sha256 alani eksik.")
    for key in ("script", "model_onnx", "mat_kaynak", "dataset_jpeg"):
        if not _is_valid_sha256(sha_block.get(key)):
            raise ValueError(f"Gecersiz veya eksik SHA256 ({key}): {sha_block.get(key)!r}")
    for key in ("script", "model_onnx", "mat_kaynak"):
        if not _is_valid_sha256(file_shas.get(key)) or file_shas[key] != sha_block[key]:
            raise ValueError(f"Dosya SHA256 uyusmuyor ({key}).")

    if not _is_valid_sha256(cpu.get("dataset_jpeg_sha256")) or cpu.get("dataset_jpeg_sha256") != tidl.get("dataset_jpeg_sha256"):
        raise ValueError("CPU ve TIDL dataset_jpeg_sha256 uyusmuyor.")
    if sha_block["dataset_jpeg"] != cpu["dataset_jpeg_sha256"]:
        raise ValueError("Ozet dataset_jpeg SHA256 uyusmuyor.")
    if cpu.get("model_sha256") != sha_block["model_onnx"] or tidl.get("model_sha256") != sha_block["model_onnx"]:
        raise ValueError("Ham JSON model_sha256 degerleri uyusmuyor.")
    if cpu.get("mat_sha256") != sha_block["mat_kaynak"] or tidl.get("mat_sha256") != sha_block["mat_kaynak"]:
        raise ValueError("Ham JSON mat_sha256 degerleri uyusmuyor.")

    rc = _recompute_single(cpu)
    rt = _recompute_single(tidl)
    if rc["ids"] != rt["ids"]:
        raise ValueError("CPU ve TIDL cift kimlik sirasi uyusmuyor.")
    if rc["neg_ids"] != rt["neg_ids"]:
        raise ValueError("CPU ve TIDL olumsuz kontrol kimlikleri uyusmuyor.")
    if rc["scen_counts"] != ozet["denge"]["senaryolar"]:
        raise ValueError("Senaryo sayilari ozet ile uyusmuyor.")

    for recomputed, section_key in ((rc, "cpu"), (rt, "tidl_int16_host_emulasyon")):
        sec = ozet[section_key]
        if sec["kabul_edilen_cift"] != recomputed["kabul_edilen_cift"]:
            raise ValueError(f"{section_key} kabul_edilen_cift uyusmuyor.")
        if sec["gecersiz_sahne_sayisi"] != recomputed["gecersiz_sahne_sayisi"]:
            raise ValueError(f"{section_key} gecersiz_sahne_sayisi uyusmuyor.")
        km = sec["kabul_edilen_metrikler"]
        _check_close(km["hata_makro_f1"], recomputed["hata_makro_f1"], f"{section_key}.hata_makro_f1")
        _check_close(km["goz_dogruluk"], recomputed["goz_dogruluk"], f"{section_key}.goz_dogruluk")
        for st_name in STATES:
            _check_close(km[f"f1_{st_name}"], recomputed["f1"][st_name], f"{section_key}.f1_{st_name}")
        if km["tam_eslesme_sayisi"] != recomputed["tam_eslesme_sayisi"]:
            raise ValueError(f"{section_key} tam_eslesme_sayisi uyusmuyor.")
        if km["kacan_kit"] != recomputed["kacan_kit"] or km["yanlis_alarm"] != recomputed["yanlis_alarm"]:
            raise ValueError(f"{section_key} kacan_kit/yanlis_alarm uyusmuyor.")
        if km["karisiklik_matrisi"] != recomputed["cm"]:
            raise ValueError(f"{section_key} karisiklik_matrisi uyusmuyor.")
        duz = sec["duzeltme_onerileri"]
        if (
            duz["toplam_tekil_oneri"] != recomputed["total_actions"]
            or duz["yanlis_tekil_oneri"] != recomputed["wrong_individual_actions"]
            or duz["yanlis_duzeltme_cift_sayisi"] != recomputed["wrong_action_pairs"]
            or duz["cozulemeyen_cift_sayisi"] != recomputed["unresolved_pairs"]
        ):
            raise ValueError(f"{section_key} duzeltme_onerileri uyusmuyor.")
        ok_neg = sec["olumsuz_kontroller"]
        if ok_neg["reddedilen"] != recomputed["neg_rejected"] or ok_neg["kategoriler"] != recomputed["neg_by_type"]:
            raise ValueError(f"{section_key} olumsuz_kontroller uyusmuyor.")

    cell_diffs = 0
    pair_diffs = 0
    action_diffs = 0
    dist_diffs = []
    common_acc = 0
    for pc, pt in zip(cpu["pairs"], tidl["pairs"]):
        if pc["accepted"] != pt["accepted"]:
            raise ValueError(f"Kabul durumu farkli: {pc['id']}")
        if not pc["accepted"]:
            continue
        common_acc += 1
        d = sum(1 for a, b in zip(pc["pred"], pt["pred"]) if a != b)
        cell_diffs += d
        if d > 0:
            pair_diffs += 1
        if pc["actions"] != pt["actions"]:
            action_diffs += 1
        dist_diffs.extend(abs(float(a) - float(b)) for a, b in zip(pc["distances"], pt["distances"]))

    parity = ozet["cpu_vs_tidl"]
    if (
        parity["ortak_kabul_edilen_cift"] != common_acc
        or parity["ortak_goz_sayisi"] != common_acc * 12
        or parity["degisen_goz_sayisi"] != cell_diffs
        or parity["degisen_cift_sayisi"] != pair_diffs
        or parity["degisen_eylem_cift_sayisi"] != action_diffs
    ):
        raise ValueError("cpu_vs_tidl esitlik sayilari uyusmuyor.")
    _check_close(parity["max_abs_mesafe_farki"], max(dist_diffs) if dist_diffs else 0.0, "max_abs_mesafe_farki")
    _check_close(parity["ort_abs_mesafe_farki"], (sum(dist_diffs) / len(dist_diffs)) if dist_diffs else 0.0, "ort_abs_mesafe_farki")

    return {"cpu": rc, "tidl": rt, "cell_diffs": cell_diffs, "common_cells": common_acc * 12}


def verify_kor_kamera(kor_dir: Path, script_path: Path, model_path: Path) -> dict:
    for fname in ("cpu_raw.json", "tidl_raw.json", "ozet.json"):
        if not (kor_dir / fname).is_file():
            raise ValueError(f"Gerekli JSON dosyasi eksik: {kor_dir / fname}")
    file_shas = {
        "script": _require_sha256(script_path, "script"),
        "model_onnx": _require_sha256(model_path, "model_onnx"),
        "mat_kaynak": _require_sha256(kor_dir / "altlik_a4_1188x840.png", "mat_kaynak"),
    }
    cpu = json.loads((kor_dir / "cpu_raw.json").read_text(encoding="utf-8"))
    tidl = json.loads((kor_dir / "tidl_raw.json").read_text(encoding="utf-8"))
    ozet = json.loads((kor_dir / "ozet.json").read_text(encoding="utf-8"))
    return verify_kor_kamera_data(cpu, tidl, ozet, file_shas)


class KorKameraDenetimTests(unittest.TestCase):
    def test_frozen_artifacts_consistent(self):
        res = verify_kor_kamera(KOR_DIR, SCRIPT_PATH, MODEL_PATH)
        self.assertEqual(res["common_cells"], 2880)
        self.assertEqual(res["cpu"]["compare_actions"], res["tidl"]["compare_actions"])

    def test_in_memory_mutations_and_missing_files_rejected(self):
        # First confirm real data passes in memory
        file_shas = {
            "script": _require_sha256(SCRIPT_PATH, "script"),
            "model_onnx": _require_sha256(MODEL_PATH, "model_onnx"),
            "mat_kaynak": _require_sha256(KOR_DIR / "altlik_a4_1188x840.png", "mat_kaynak"),
        }
        cpu_orig = json.loads((KOR_DIR / "cpu_raw.json").read_text(encoding="utf-8"))
        tidl_orig = json.loads((KOR_DIR / "tidl_raw.json").read_text(encoding="utf-8"))
        ozet_orig = json.loads((KOR_DIR / "ozet.json").read_text(encoding="utf-8"))
        base = verify_kor_kamera_data(cpu_orig, tidl_orig, ozet_orig, file_shas)
        self.assertEqual(base["common_cells"], 2880)

        # Missing required script / model / raster file is never skipped
        with self.assertRaises(ValueError):
            verify_kor_kamera(KOR_DIR, ROOT / "yok_betik.py", MODEL_PATH)
        with self.assertRaises(ValueError):
            verify_kor_kamera(KOR_DIR, SCRIPT_PATH, ROOT / "yok_model.onnx")
        with self.assertRaises(ValueError):
            verify_kor_kamera(ROOT / "yok_klasor", SCRIPT_PATH, MODEL_PATH)

        # Pure in-memory tampering cases (zero disk writes)
        mutations = []
        m = copy.deepcopy(cpu_orig); m["pairs"].pop(); mutations.append(("missing_pair", m, tidl_orig, ozet_orig, file_shas))
        m = copy.deepcopy(tidl_orig); m["engine_name"] = "OpenCV CPU"; mutations.append(("same_engine", cpu_orig, m, ozet_orig, file_shas))
        m = copy.deepcopy(tidl_orig); m["pairs"][0]["pred"][0] = (m["pairs"][0]["pred"][0] + 1) % 4; mutations.append(("pred_changed", cpu_orig, m, ozet_orig, file_shas))
        m = copy.deepcopy(tidl_orig); m["pairs"][0]["actions"] = ["Sahte eylem."]; mutations.append(("action_changed", cpu_orig, m, ozet_orig, file_shas))
        m = copy.deepcopy(ozet_orig); m["uyari"] = ""; mutations.append(("empty_warning", cpu_orig, tidl_orig, m, file_shas))
        m = copy.deepcopy(tidl_orig); m["pairs"][0]["distances"][0] = float("nan"); mutations.append(("nan_distance", cpu_orig, m, ozet_orig, file_shas))
        m = copy.deepcopy(ozet_orig); m["cpu"]["kabul_edilen_metrikler"]["hata_makro_f1"] = float("inf"); mutations.append(("inf_metric", cpu_orig, tidl_orig, m, file_shas))
        m = copy.deepcopy(ozet_orig); m["sha256"]["script"] = "bozuk"; mutations.append(("bad_sha", cpu_orig, tidl_orig, m, file_shas))
        m = copy.deepcopy(cpu_orig); m["negative_controls"].pop(); mutations.append(("missing_neg", m, tidl_orig, ozet_orig, file_shas))

        for name, c_arg, t_arg, o_arg, s_arg in mutations:
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    verify_kor_kamera_data(c_arg, t_arg, o_arg, s_arg)


if __name__ == "__main__":
    unittest.main()
