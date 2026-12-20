#!/usr/bin/env python3
"""T3 Gemstone O1 (bcefdda) 240+24 kor sentetik kamera dogrulama yardimcisi.

Depo koduna, modele, test verisine veya dondurulmus betige dokunmadan
training/kor_kamera_sinama.py betigini degistirmeden calistirir; O1 donanim,
TIDL EP, 12 goz/oneri guvenligi, 24/24 olumsuz kontrol (kayip marker dahil),
ayni-kart CPU vs TIDL esitligi ve ARM/x86 goruntu uretim farki ozetlerini uretir.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import cv2
import numpy as np

EXPECTED_SCRIPT_SHA = "b0f2cff984b01745edd7940effb00e27e351e15a9513ad5ed735ec50f38c0e2a"
EXPECTED_MODEL_SHA = "2055544e5d202aefe54167c19bc0b02bbfc76ccea6d04a68c0aed12f40909dc3"
EXPECTED_MAT_SHA = "2502a392ebdc50b7f164bc2dc2c44d1e488c28a81ec2469c98e9a191d9bd76e3"
EXPECTED_PLAN_SHA = "1b175155c0921dbf1d7c24d835cd7466d59143903d27b30205219ee9ebc36d74"
EXPECTED_OZET_SHA = "21a686122222915a7068efdcfe352a646f1e66647491b0ca713d710d61efd842"
EXPECTED_CORE_BCEFDDA_SHA = "cb14b6168b2b876fa502bbcc5751d7dc48b11c3442b0c82cea49ba5ae2a0917e"
EXPECTED_TIDL_BCEFDDA_SHA = "9f1448aaf535010c78630087f8135fe128523cf7d534f4bc65c494d2f49c53a8"
EXPECTED_O1_HAZIR_SHA = "82a647e5a68fd18de02bf0662527d3a8644b448b0b19f2bb2e9ca51ed3ca5811"

X86_LINUX_DATASET_JPEG_SHA = "bb6cb3533b745fa4d5d9ee9cb65ae127f583874ade8d35ad28194610c794f8e1"
X86_WIN_DATASET_JPEG_SHA = "8e421c505c3f17ba0c0962d0dc5c24a7f2592ebfb5e98cc23c9908f537e856b4"

MASTER_SEED = 20260719
NEG_SEED = 20260799
THRESHOLD = 0.2
STATES = ("ok", "missing", "extra", "wrong")
SCENARIO_PLAN = (
    ("dogru", 80),
    ("eksik", 26),
    ("fazla", 26),
    ("yanlis", 28),
    ("ikili_degisim", 28),
    ("uclu_degisim", 26),
    ("karisik", 26),
)
NEG_PLAN = (
    ("gizli_kose", 6),
    ("sinir_tasma", 6),
    ("uzak_kucuk", 6),
    ("karanlik", 6),
)
PROBE_PAIRS = (
    (0, "dogru"),
    (1, "dogru"),
    (188, "uclu_degisim"),
    (236, "karisik"),
)


def _safe_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_canonical_json(obj: Any) -> str:
    encoded = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_inside(child: Path, parent: Path) -> bool:
    c_res = child.resolve()
    p_res = parent.resolve()
    if c_res == p_res:
        return True
    try:
        c_res.relative_to(p_res)
        return True
    except ValueError:
        return False


def _child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("PYTHONUTF8", "1")
    return env


def _best_effort_git_info(repo_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"commit": None, "kirli": None}
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if head.returncode == 0:
            info["commit"] = head.stdout.strip() or None
        st = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if st.returncode == 0:
            info["kirli"] = bool(st.stdout.strip())
    except Exception:
        pass
    return info


def _run_preflight_subprocess(repo_dir: Path, pc_prova: bool) -> tuple[bool, dict[str, Any]]:
    """o1_hazir denetimini kisa omurlu alt surecte calistirir (C7x/TIDL kaynagini serbest birakir)."""
    src_dir = repo_dir / "src"
    model_path = repo_dir / "model" / "yerli-yerinde.onnx"
    artifacts_dir = repo_dir / "model" / "artifacts"

    if pc_prova:
        code_snippet = (
            "import json, pathlib, sys; "
            "sys.dont_write_bytecode = True; "
            "sys.path.insert(0, sys.argv[1]); "
            "import o1_hazir; "
            "ok, det, msg = o1_hazir.check_bundle(pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])); "
            "print(json.dumps({'hazir': ok, 'mod': 'pc_prova', 'paket': {'basarili': ok, 'mesaj': msg, 'detay': det}}, ensure_ascii=False)); "
            "sys.exit(0 if ok else 3)"
        )
    else:
        code_snippet = (
            "import json, pathlib, sys; "
            "sys.dont_write_bytecode = True; "
            "sys.path.insert(0, sys.argv[1]); "
            "import o1_hazir; "
            "code, rep = o1_hazir.run_checks(scenario='mixed', model_path=pathlib.Path(sys.argv[2]), artifacts_dir=pathlib.Path(sys.argv[3])); "
            "print(json.dumps(rep, ensure_ascii=False)); "
            "sys.exit(code)"
        )

    proc = subprocess.run(
        [sys.executable, "-B", "-c", code_snippet, str(src_dir), str(model_path), str(artifacts_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env(),
        check=False,
    )
    parsed: dict[str, Any] = {}
    for line in reversed(proc.stdout.splitlines()):
        line_s = line.strip()
        if line_s.startswith("{") and line_s.endswith("}"):
            try:
                parsed = json.loads(line_s)
                break
            except ValueError:
                pass
    if not parsed:
        parsed = {
            "hazir": False,
            "kod": proc.returncode,
            "hata": (proc.stderr or proc.stdout).strip()[:400],
        }
    ok = proc.returncode == 0 and bool(parsed.get("hazir"))
    return ok, parsed


def _run_kor_backend(repo_dir: Path, mat_png: Path, backend: str, out_json: Path) -> float:
    script = repo_dir / "training" / "kor_kamera_sinama.py"
    t0 = time.perf_counter()
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            "--repo",
            str(repo_dir),
            "--mat-png",
            str(mat_png),
            "--backend",
            backend,
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env(),
        check=False,
    )
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"kor_kamera_sinama.py --backend {backend} basarisiz (kod={proc.returncode}): {err[:600]}")
    if proc.stdout.strip():
        print(f"  {proc.stdout.strip()}")
    return wall_s


def _run_kor_compare(repo_dir: Path, cpu_json: Path, tidl_json: Path, out_json: Path) -> None:
    script = repo_dir / "training" / "kor_kamera_sinama.py"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            "--compare",
            str(cpu_json),
            str(tidl_json),
            "--out",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_child_env(),
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"kor_kamera_sinama.py --compare basarisiz (kod={proc.returncode}): {err[:600]}")


def _load_module_readonly(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Modul yuklenemedi: {path.name}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_arm_x86_probe(repo_dir: Path, mat_png: Path) -> dict[str, Any]:
    """4 temsilci ana cift + 24 olumsuz kontrol uzerinde ARM/x86 kare ozetleri ve core.align() gecikmesi."""
    src_str = str(repo_dir / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    import core  # noqa: E402

    ks = _load_module_readonly("kor_kamera_sinama_ro", repo_dir / "training" / "kor_kamera_sinama.py")
    base_mat, _ = ks.load_mat_image(repo_dir, mat_png)

    t0_probe = time.perf_counter()
    pair_probes: list[dict[str, Any]] = []
    align_720_ms: list[float] = []
    align_1080_ms: list[float] = []

    for pair_idx, scenario in PROBE_PAIRS:
        rng = np.random.default_rng(ks.MASTER_SEED + pair_idx * 9973)
        res_size = ks.RESOLUTIONS[pair_idx % 2]
        ref_parts, now_parts, _truth = ks.build_kit_and_fault(scenario, rng)

        ang_l1 = float(rng.uniform(0.0, math.tau))
        ld1 = (math.cos(ang_l1), math.sin(ang_l1))
        j_ref = [(float(rng.uniform(-4.0, 4.0)), float(rng.uniform(-4.0, 4.0)), 0.0) for _ in range(12)]
        mat_ref = ks.composite_kit_on_mat(base_mat, ref_parts, j_ref, ld1, float(rng.uniform(0.20, 0.34)))
        cam_ref, jpg_ref = ks.project_mat_to_camera(mat_ref, res_size, rng)

        ang_l2 = float(rng.uniform(0.0, math.tau))
        ld2 = (math.cos(ang_l2), math.sin(ang_l2))
        j_now = []
        for s_i in range(12):
            moved = (ref_parts[s_i] is None) != (now_parts[s_i] is None) or (
                ref_parts[s_i] is not None
                and now_parts[s_i] is not None
                and ref_parts[s_i].part_id != now_parts[s_i].part_id
            )
            lim_xy = 8.0 if moved else 6.4
            lim_ang = 12.0 if moved else 8.0
            j_now.append(
                (
                    j_ref[s_i][0] + float(rng.uniform(-lim_xy, lim_xy)) * (0.5 if not moved else 1.0),
                    j_ref[s_i][1] + float(rng.uniform(-lim_xy, lim_xy)) * (0.5 if not moved else 1.0),
                    float(rng.uniform(-lim_ang, lim_ang)),
                )
            )
        mat_now = ks.composite_kit_on_mat(base_mat, now_parts, j_now, ld2, float(rng.uniform(0.20, 0.34)))
        cam_now, jpg_now = ks.project_mat_to_camera(mat_now, res_size, rng)

        frame_info: dict[str, Any] = {}
        for label, mat_img, cam_img, jpg_bytes in (
            ("ref", mat_ref, cam_ref, jpg_ref),
            ("now", mat_now, cam_now, jpg_now),
        ):
            ta = time.perf_counter_ns()
            core.align(cam_img)
            a_ms = (time.perf_counter_ns() - ta) / 1e6
            if res_size[0] == 1280:
                align_720_ms.append(a_ms)
            else:
                align_1080_ms.append(a_ms)
            mean_bgr = [round(float(x), 4) for x in cam_img.mean(axis=(0, 1))]
            std_bgr = [round(float(x), 4) for x in cam_img.std(axis=(0, 1))]
            frame_info[label] = {
                "composite_mat_sha256": _sha256_bytes(np.ascontiguousarray(mat_img).tobytes()),
                "jpeg_sha256": _sha256_bytes(jpg_bytes),
                "jpeg_bytes": len(jpg_bytes),
                "decoded_bgr_sha256": _sha256_bytes(np.ascontiguousarray(cam_img).tobytes()),
                "mean_bgr": mean_bgr,
                "std_bgr": std_bgr,
                "align_ms": round(a_ms, 3),
            }

        pair_probes.append(
            {
                "id": f"k{pair_idx:03d}_{scenario}",
                "resolution": f"{res_size[0]}x{res_size[1]}",
                **frame_info,
            }
        )

    neg_hasher = hashlib.sha256()
    neg_cat_hashers = {nt: hashlib.sha256() for nt, _ in ks.NEG_PLAN}
    neg_align_ms: list[float] = []
    neg_idx = 0
    for neg_type, count in ks.NEG_PLAN:
        for _ in range(count):
            rng = np.random.default_rng(ks.NEG_SEED + neg_idx * 7919)
            ref_parts, _, _ = ks.build_kit_and_fault("dogru", rng)
            j_zero = [(0.0, 0.0, 0.0) for _ in range(12)]
            mat = ks.composite_kit_on_mat(base_mat, ref_parts, j_zero, (0.7, 0.7), 0.25)

            fill_ov = None
            dark_ov = None
            res_size = (1280, 720)
            if neg_type == "gizli_kose":
                corners = [(9, 9), (268, 9), (268, 181), (9, 181)]
                mx, my = corners[neg_idx % 4]
                x1 = max(0, int((mx - 4) * ks.PPM))
                y1 = max(0, int((my - 4) * ks.PPM))
                x2 = min(ks.MAT_W, int((mx + 24) * ks.PPM))
                y2 = min(ks.MAT_H, int((my + 24) * ks.PPM))
                cv2.rectangle(mat, (x1, y1), (x2, y2), (38, 42, 48), -1)
            elif neg_type == "sinir_tasma":
                slot = neg_idx % 12
                row, col = divmod(slot, 4)
                x0 = int(round((ks.CELL_ORIGIN_MM[0] + col * ks.CELL_PITCH_MM) * ks.PPM))
                y0 = int(round((ks.CELL_ORIGIN_MM[1] + row * ks.CELL_PITCH_MM) * ks.PPM))
                cv2.rectangle(mat, (x0, y0), (x0 + 38, y0 + ks.CELL_PX), (28, 30, 34), -1)
            elif neg_type == "uzak_kucuk":
                fill_ov = 0.25
            elif neg_type == "karanlik":
                dark_ov = 0.18

            cam_neg, jpg_neg = ks.project_mat_to_camera(
                mat, res_size, rng, fill_override=fill_ov, darken_override=dark_ov
            )
            neg_hasher.update(jpg_neg)
            neg_cat_hashers[neg_type].update(jpg_neg)
            ta = time.perf_counter_ns()
            try:
                core.align(cam_neg)
            except ValueError:
                pass
            neg_align_ms.append((time.perf_counter_ns() - ta) / 1e6)
            neg_idx += 1

    all_align = align_720_ms + align_1080_ms
    return {
        "sure_sn": round(time.perf_counter() - t0_probe, 3),
        "neg_jpeg_sha256": neg_hasher.hexdigest(),
        "neg_kategori_jpeg_sha256": {k: h.hexdigest() for k, h in neg_cat_hashers.items()},
        "align_ms": {
            "720p_ort": round(float(np.mean(align_720_ms)), 3) if align_720_ms else None,
            "1080p_ort": round(float(np.mean(align_1080_ms)), 3) if align_1080_ms else None,
            "ornek_genel_ort": round(float(np.mean(all_align)), 3) if all_align else None,
            "olumsuz_ort": round(float(np.mean(neg_align_ms)), 3) if neg_align_ms else None,
            "olumsuz_p95": round(float(np.percentile(neg_align_ms, 95)), 3) if neg_align_ms else None,
        },
        "ornek_ciftler": pair_probes,
    }


def _recompute_single(raw: dict[str, Any]) -> dict[str, Any]:
    pairs = raw.get("pairs", [])
    if not isinstance(pairs, list) or len(pairs) != 240:
        raise ValueError(f"Beklenen 240 cift, bulunan: {len(pairs) if isinstance(pairs, list) else 0}")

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
    by_scen: dict[str, dict[str, int]] = {}
    wrong_action_ids: list[str] = []
    unresolved_ids: list[str] = []

    for rec in pairs:
        sc = rec["scenario"]
        st_b = by_scen.setdefault(sc, {"toplam": 0, "kabul": 0, "tam": 0, "kacan": 0, "ya": 0, "yanlis_eylem": 0})
        st_b["toplam"] += 1
        if not rec["accepted"]:
            continue
        acc += 1
        st_b["kabul"] += 1
        truth = rec["truth"]
        pred = rec["pred"]
        for t, p in zip(truth, pred):
            cm[int(t)][int(p)] += 1
        if truth == pred:
            exact += 1
            st_b["tam"] += 1
        is_bad = any(t != 0 for t in truth)
        is_alarm = any(p != 0 for p in pred)
        if is_bad:
            bad_kits += 1
            if not is_alarm:
                missed_kits += 1
                st_b["kacan"] += 1
        else:
            ok_kits += 1
            if is_alarm:
                false_alarms += 1
                st_b["ya"] += 1
        acts = rec["actions"]
        total_actions += len(acts)
        compare_actions += sum(1 for a in acts if "referansla karşılaştırın" in a)
        ae = rec["action_eval"]
        wrong_ind += int(ae["wrong_individual_actions"])
        if not ae["pair_action_correct"]:
            wrong_pairs += 1
            st_b["yanlis_eylem"] += 1
            wrong_action_ids.append(rec["id"])
        if not ae["resolved_to_ref"]:
            unresolved += 1
            unresolved_ids.append(rec["id"])

    f1 = []
    for k in range(4):
        tp = cm[k][k]
        denom = sum(cm[k]) + sum(cm[r][k] for r in range(4))
        f1.append((2.0 * tp / denom) if denom > 0 else 0.0)
    total_cells = acc * 12
    correct_cells = sum(cm[k][k] for k in range(4))

    neg = raw.get("negative_controls", [])
    neg_by_type: dict[str, str] = {}
    neg_reasons: dict[str, list[str]] = {}
    gizli_kose_marker_ok = True
    for nt, cnt in NEG_PLAN:
        sub = [n for n in neg if n["type"] == nt]
        rej_c = sum(1 for n in sub if n["rejected"])
        neg_by_type[nt] = f"{rej_c}/{cnt}"
        reasons = sorted({str(n["reason"]) for n in sub if n.get("reason")})
        neg_reasons[nt] = reasons
        if nt == "gizli_kose":
            if len(sub) != cnt or rej_c != cnt:
                gizli_kose_marker_ok = False
            for n in sub:
                if "Dört köşe işaretini" not in str(n.get("reason") or ""):
                    gizli_kose_marker_ok = False

    timing = raw.get("timing_ms") or {}
    return {
        "motor": raw.get("engine_name"),
        "toplam_cift": len(pairs),
        "kabul_edilen_cift": acc,
        "gecersiz_sahne_sayisi": len(pairs) - acc,
        "hata_makro_f1": round(sum(f1[1:]) / 3.0, 6),
        "f1": {name: round(val, 6) for name, val in zip(STATES, f1)},
        "goz_dogruluk": round((correct_cells / total_cells) if total_cells else 0.0, 6),
        "dogru_goz": f"{correct_cells}/{total_cells}",
        "tam_eslesme_sayisi": exact,
        "tam_eslesme_orani": round(exact / len(pairs), 6),
        "hatali_kit": bad_kits,
        "kacan_kit": missed_kits,
        "dogru_kit": ok_kits,
        "yanlis_alarm": false_alarms,
        "karisiklik_matrisi": cm,
        "duzeltme_onerileri": {
            "toplam_tekil_oneri": total_actions,
            "yanlis_tekil_oneri": wrong_ind,
            "yanlis_duzeltme_cift_sayisi": wrong_pairs,
            "cozulemeyen_cift_sayisi": unresolved,
            "karsilastirma_oneri_sayisi": compare_actions,
            "yanlis_duzeltme_ciftleri": wrong_action_ids,
            "cozulemeyen_ciftler": unresolved_ids,
        },
        "senaryo_kirilimi": {
            sc: {
                "kabul": f"{v['kabul']}/{v['toplam']}",
                "tam_eslesme": f"{v['tam']}/{v['toplam']}",
                "yanlis_eylem": f"{v['yanlis_eylem']}/{v['kabul']}",
                "kacan_kit": v["kacan"],
                "yanlis_alarm": v["ya"],
            }
            for sc, v in by_scen.items()
        },
        "olumsuz_kontroller": {
            "toplam": len(neg),
            "reddedilen": sum(1 for n in neg if n["rejected"]),
            "kategoriler": neg_by_type,
            "kayip_marker_dogrulandi": gizli_kose_marker_ok,
            "nedenler": neg_reasons,
        },
        "gecikme_ms": {
            "mean": round(float(timing["mean"]), 3) if timing.get("mean") is not None else None,
            "p95": round(float(timing["p95"]), 3) if timing.get("p95") is not None else None,
        },
    }


def _compare_pair_runs(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    acc_diffs = 0
    cell_diffs = 0
    pair_diffs = 0
    action_diffs = 0
    action_diff_ids: list[str] = []
    pred_diff_ids: list[str] = []
    dist_diffs: list[float] = []
    common_acc = 0

    for pa, pb in zip(a["pairs"], b["pairs"]):
        if pa["id"] != pb["id"]:
            raise ValueError(f"Cift kimlik uyusmazligi: {pa['id']} != {pb['id']}")
        if pa["accepted"] != pb["accepted"]:
            acc_diffs += 1
            continue
        if not pa["accepted"]:
            continue
        common_acc += 1
        c_d = sum(1 for x, y in zip(pa["pred"], pb["pred"]) if x != y)
        cell_diffs += c_d
        if c_d > 0:
            pair_diffs += 1
            pred_diff_ids.append(pa["id"])
        if pa["actions"] != pb["actions"]:
            action_diffs += 1
            action_diff_ids.append(pa["id"])
        dist_diffs.extend(abs(float(x) - float(y)) for x, y in zip(pa["distances"], pb["distances"]))

    neg_diffs = sum(
        1
        for na, nb in zip(a["negative_controls"], b["negative_controls"])
        if bool(na["rejected"]) != bool(nb["rejected"])
    )
    return {
        "ayni_dataset_jpeg_sha256": a.get("dataset_jpeg_sha256") == b.get("dataset_jpeg_sha256"),
        "ortak_kabul_edilen_cift": common_acc,
        "ortak_goz_sayisi": common_acc * 12,
        "kabul_farki_sayisi": acc_diffs,
        "degisen_goz_sayisi": cell_diffs,
        "degisen_cift_sayisi": pair_diffs,
        "degisen_eylem_cift_sayisi": action_diffs,
        "olumsuz_kontrol_farki": neg_diffs,
        "max_abs_mesafe_farki": round(float(max(dist_diffs)), 6) if dist_diffs else 0.0,
        "ort_abs_mesafe_farki": round(float(np.mean(dist_diffs)), 6) if dist_diffs else 0.0,
        "tahmin_farkli_ciftler": pred_diff_ids,
        "eylem_farkli_ciftler": action_diff_ids,
    }


def _render_markdown(ozet: dict[str, Any]) -> str:
    don = ozet["donanim"]
    pro = ozet["protokol"]
    cpu = ozet["cpu"]
    tidl = ozet.get("tidl")
    same = ozet.get("ayni_kart_cpu_vs_tidl")
    x86 = ozet.get("x86_referans_karsilastirma") or {}
    probe = ozet["arm_x86_kare_probu"]
    sure = ozet["sure_sn"]

    lines = [
        f"# 240+24 Kör Sentetik Kamera Doğrulama Özeti ({ozet['mod']})",
        "",
        f"- **Sonuç:** `{'GEÇTİ' if ozet['denetim_gecti'] else 'BAŞARISIZ'}`",
        f"- **Ortam:** `{don['os']}/{don['arch']}` · Python `{don['python']}` · OpenCV `{don['opencv']}` · NumPy `{don['numpy']}` · O1 Kart Teyitli: `{don['kart_teyitli']}` (SoC: `{don.get('soc')}`)",
        f"- **Git / Kod:** commit `{pro['git_commit']}` (kirli: `{pro['git_kirli']}`) · `core.py` bcefdda eşleşti: `{pro['bcefdda_core_eslesti']}` · `tidl.py` bcefdda eşleşti: `{pro['bcefdda_tidl_eslesti']}`",
        f"- **Protokol SHA256:** `{pro['protokol_sha256']}` (tohumlar `20260719` / `20260799`, eşik `0,20`)",
        f"- **Dataset JPEG SHA256 (480 kare):** `{pro['dataset_jpeg_sha256']}` (x86 Linux `bb6cb353...` ile aynı: `{pro['x86_linux_ile_ayni_jpeg']}`, Win `8e421c50...` ile aynı: `{pro['x86_win_ile_ayni_jpeg']}`)",
        f"- **Olumsuz Kontrol JPEG SHA256 (24 kare):** `{probe['neg_jpeg_sha256']}`",
        "",
        "## Motor Metrikleri",
        "",
        "| Ölçüt | OpenCV CPU | TIDL EP |",
        "|---|---:|---:|",
        f"| Kabul edilen çift | `{cpu['kabul_edilen_cift']}/240` | `{tidl['kabul_edilen_cift']}/240` |" if tidl else f"| Kabul edilen çift | `{cpu['kabul_edilen_cift']}/240` | `—` |",
        f"| Hata makro F1 | `{cpu['hata_makro_f1']:.6f}` | `{tidl['hata_makro_f1']:.6f}` |" if tidl else f"| Hata makro F1 | `{cpu['hata_makro_f1']:.6f}` | `—` |",
        f"| Göz doğruluğu | `{cpu['dogru_goz']}` (`{cpu['goz_dogruluk']:.6f}`) | `{tidl['dogru_goz']}` (`{tidl['goz_dogruluk']:.6f}`) |" if tidl else f"| Göz doğruluğu | `{cpu['dogru_goz']}` (`{cpu['goz_dogruluk']:.6f}`) | `—` |",
        f"| Tam eşleşme | `{cpu['tam_eslesme_sayisi']}/240` | `{tidl['tam_eslesme_sayisi']}/240` |" if tidl else f"| Tam eşleşme | `{cpu['tam_eslesme_sayisi']}/240` | `—` |",
        f"| Kaçan kit / Yanlış alarm | `{cpu['kacan_kit']}/160` · `{cpu['yanlis_alarm']}/80` | `{tidl['kacan_kit']}/160` · `{tidl['yanlis_alarm']}/80` |" if tidl else f"| Kaçan kit / Yanlış alarm | `{cpu['kacan_kit']}/160` · `{cpu['yanlis_alarm']}/80` | `—` |",
        f"| Yanlış tekil öneri | `{cpu['duzeltme_onerileri']['yanlis_tekil_oneri']}/{cpu['duzeltme_onerileri']['toplam_tekil_oneri']}` | `{tidl['duzeltme_onerileri']['yanlis_tekil_oneri']}/{tidl['duzeltme_onerileri']['toplam_tekil_oneri']}` |" if tidl else f"| Yanlış tekil öneri | `{cpu['duzeltme_onerileri']['yanlis_tekil_oneri']}/{cpu['duzeltme_onerileri']['toplam_tekil_oneri']}` | `—` |",
        f"| Olumsuz red / Kayıp marker (`gizli_kose`) | `{cpu['olumsuz_kontroller']['reddedilen']}/24` · `{cpu['olumsuz_kontroller']['kategoriler']['gizli_kose']}` (`{cpu['olumsuz_kontroller']['kayip_marker_dogrulandi']}`) | `{tidl['olumsuz_kontroller']['reddedilen']}/24` · `{tidl['olumsuz_kontroller']['kategoriler']['gizli_kose']}` (`{tidl['olumsuz_kontroller']['kayip_marker_dogrulandi']}`) |" if tidl else f"| Olumsuz red / Kayıp marker (`gizli_kose`) | `{cpu['olumsuz_kontroller']['reddedilen']}/24` · `{cpu['olumsuz_kontroller']['kategoriler']['gizli_kose']}` (`{cpu['olumsuz_kontroller']['kayip_marker_dogrulandi']}`) | `—` |",
        f"| `encode+encode+compare` ort / p95 (ms) | `{cpu['gecikme_ms']['mean']}` / `{cpu['gecikme_ms']['p95']}` | `{tidl['gecikme_ms']['mean']}` / `{tidl['gecikme_ms']['p95']}` |" if tidl else f"| `encode+encode+compare` ort / p95 (ms) | `{cpu['gecikme_ms']['mean']}` / `{cpu['gecikme_ms']['p95']}` | `—` |",
        f"| Toplam duvar saati (sn) | `{sure['cpu_sn']}` | `{sure.get('tidl_sn', '—')}` |",
        "",
    ]

    if same is not None:
        lines.extend(
            [
                "## Aynı Kart CPU vs TIDL Eşitliği",
                "",
                f"- Aynı `dataset_jpeg_sha256`: `{same['ayni_dataset_jpeg_sha256']}`",
                f"- Göz farkı: `{same['degisen_goz_sayisi']}/{same['ortak_goz_sayisi']}` · Çift farkı: `{same['degisen_cift_sayisi']}/{same['ortak_kabul_edilen_cift']}` · Eylem farkı: `{same['degisen_eylem_cift_sayisi']}/{same['ortak_kabul_edilen_cift']}` · Olumsuz farkı: `{same['olumsuz_kontrol_farki']}/24`",
                f"- Mesafe farkı (maks / ort): `{same['max_abs_mesafe_farki']}` / `{same['ort_abs_mesafe_farki']}` · TIDL hızlanma (`encode+compare`): `{same.get('tidl_hizlanma')}×`",
                "",
            ]
        )

    if x86:
        lines.append("## Dondurulmuş x86 Linux (`f478663`) Referans Karşılaştırması")
        lines.append("")
        for key in ("cpu_vs_x86_cpu", "tidl_vs_x86_tidl"):
            if key in x86:
                c = x86[key]
                lines.append(
                    f"- `{key}`: aynı JPEG `{c['ayni_dataset_jpeg_sha256']}`, göz farkı `{c['degisen_goz_sayisi']}/{c['ortak_goz_sayisi']}`, "
                    f"olumsuz farkı `{c['olumsuz_kontrol_farki']}/24`, maks/ort mesafe farkı `{c['max_abs_mesafe_farki']}` / `{c['ort_abs_mesafe_farki']}`, "
                    f"eylem farklı çiftler `{c['eylem_farkli_ciftler']}`"
                )
        lines.append("")

    lines.extend(
        [
            "## Hizalama (`core.align`) ve ARM/x86 Kare Probu",
            "",
            f"- `core.align` ort (ms): 720p `{probe['align_ms']['720p_ort']}`, 1080p `{probe['align_ms']['1080p_ort']}`, olumsuz ort/p95 `{probe['align_ms']['olumsuz_ort']}` / `{probe['align_ms']['olumsuz_p95']}`",
            "",
            "## Sınırlar",
            "",
        ]
    )
    for item in ozet["sinirlar"]:
        lines.append(f"- {item}")
    if ozet["hatalar"]:
        lines.extend(["", "## Başarısızlık Nedenleri", ""])
        for err in ozet["hatalar"]:
            lines.append(f"- {err}")
    return "\n".join(lines) + "\n"


def main() -> int:
    _safe_streams()
    parser = argparse.ArgumentParser(
        description="T3 Gemstone O1 uzerinde dondurulmus 240+24 kor sentetik kamera dogrulama yardimcisi."
    )
    parser.add_argument("--repo", type=Path, required=True, help="takimlar/yerli-yerinde klasoru")
    parser.add_argument("--cikti", type=Path, required=True, help="Depo disinda cikti klasoru")
    parser.add_argument(
        "--pc-prova",
        action="store_true",
        help="Yerel PC/WSL CPU provasi (O1 donanim/TIDL kapisi atlanir, yalnizca CPU kosulur)",
    )
    parser.add_argument(
        "--tidl-de-kos",
        action="store_true",
        help="--pc-prova ile birlikte WSL/host emulasyonunda TIDL gecisini de kosar",
    )
    args = parser.parse_args()

    repo_dir = args.repo.resolve()
    cikti_dir = args.cikti.resolve()
    if not repo_dir.is_dir():
        print(f"HATA: --repo klasoru bulunamadi: {args.repo.name}", file=sys.stderr)
        return 2
    if _is_inside(cikti_dir, repo_dir):
        print("HATA: --cikti klasoru --repo icinde veya ayni klasor olamaz.", file=sys.stderr)
        return 2

    script_path = repo_dir / "training" / "kor_kamera_sinama.py"
    model_path = repo_dir / "model" / "yerli-yerinde.onnx"
    mat_png = repo_dir / "docs" / "kor-kamera" / "altlik_a4_1188x840.png"
    plan_path = repo_dir / "docs" / "kor-kamera" / "PLAN.md"
    ozet_ref_path = repo_dir / "docs" / "kor-kamera" / "ozet.json"
    core_path = repo_dir / "src" / "core.py"
    tidl_path = repo_dir / "src" / "tidl.py"
    o1_hazir_path = repo_dir / "src" / "o1_hazir.py"

    for req_p, exp_sha, label in (
        (script_path, EXPECTED_SCRIPT_SHA, "training/kor_kamera_sinama.py"),
        (model_path, EXPECTED_MODEL_SHA, "model/yerli-yerinde.onnx"),
        (mat_png, EXPECTED_MAT_SHA, "docs/kor-kamera/altlik_a4_1188x840.png"),
    ):
        if not req_p.is_file():
            print(f"HATA: Gerekli dosya eksik: {label}", file=sys.stderr)
            return 2
        got_sha = _sha256_file(req_p)
        if got_sha != exp_sha:
            print(f"HATA: Dondurulmus SHA256 uyusmuyor ({label}): {got_sha} != {exp_sha}", file=sys.stderr)
            return 2

    plan_sha = _sha256_file(plan_path) if plan_path.is_file() else None
    ozet_ref_sha = _sha256_file(ozet_ref_path) if ozet_ref_path.is_file() else None
    core_sha = _sha256_file(core_path) if core_path.is_file() else None
    tidl_sha = _sha256_file(tidl_path) if tidl_path.is_file() else None
    o1_hazir_sha = _sha256_file(o1_hazir_path) if o1_hazir_path.is_file() else None
    git_info = _best_effort_git_info(repo_dir)

    protokol_sha256 = _sha256_canonical_json(
        {
            "script_sha256": EXPECTED_SCRIPT_SHA,
            "model_sha256": EXPECTED_MODEL_SHA,
            "mat_sha256": EXPECTED_MAT_SHA,
            "plan_sha256": plan_sha,
            "master_seed": MASTER_SEED,
            "neg_seed": NEG_SEED,
            "threshold": THRESHOLD,
            "scenario_plan": [list(x) for x in SCENARIO_PLAN],
            "neg_plan": [list(x) for x in NEG_PLAN],
        }
    )
    kod_sha256 = _sha256_canonical_json(
        {
            "core_py": core_sha,
            "tidl_py": tidl_sha,
            "o1_hazir_py": o1_hazir_sha,
        }
    )

    print("[1/5] Donanim, INT16 paket ve TIDL on kontrolu...", flush=True)
    pre_ok, pre_report = _run_preflight_subprocess(repo_dir, pc_prova=args.pc_prova)
    if not pre_ok:
        print(f"HATA: On kontrol basarisiz: {json.dumps(pre_report, ensure_ascii=False)}", file=sys.stderr)
        return 3

    cikti_dir.mkdir(parents=True, exist_ok=True)
    cpu_json = cikti_dir / "cpu_raw.json"
    tidl_json = cikti_dir / "tidl_raw.json"
    compare_json = cikti_dir / "compare_raw.json"

    run_tidl = (not args.pc_prova) or args.tidl_de_kos
    t0_total = time.perf_counter()

    print("[2/5] Dondurulmus kor_kamera_sinama.py (OpenCV CPU)...", flush=True)
    cpu_wall_s = _run_kor_backend(repo_dir, mat_png, "opencv", cpu_json)

    tidl_wall_s: float | None = None
    if run_tidl:
        print("[3/5] Dondurulmus kor_kamera_sinama.py (TIDL EP) + --compare...", flush=True)
        tidl_wall_s = _run_kor_backend(repo_dir, mat_png, "tidl", tidl_json)
        _run_kor_compare(repo_dir, cpu_json, tidl_json, compare_json)
    else:
        print("[3/5] TIDL adimi --pc-prova modunda atlandi.", flush=True)

    print("[4/5] ARM/x86 kare probu, olumsuz JPEG ozeti ve core.align() olcumu...", flush=True)
    probe = _run_arm_x86_probe(repo_dir, mat_png)

    print("[5/5] Bagimsiz metrik, esitlik ve guvenlik dogrulamasi...", flush=True)
    cpu_raw = json.loads(cpu_json.read_text(encoding="utf-8"))
    cpu_sum = _recompute_single(cpu_raw)

    tidl_raw: dict[str, Any] | None = None
    tidl_sum: dict[str, Any] | None = None
    same_board_cmp: dict[str, Any] | None = None
    if run_tidl:
        tidl_raw = json.loads(tidl_json.read_text(encoding="utf-8"))
        tidl_sum = _recompute_single(tidl_raw)
        same_board_cmp = _compare_pair_runs(cpu_raw, tidl_raw)
        c_ms = cpu_sum["gecikme_ms"]["mean"]
        t_ms = tidl_sum["gecikme_ms"]["mean"]
        same_board_cmp["tidl_hizlanma"] = round(c_ms / t_ms, 3) if (c_ms and t_ms and t_ms > 0) else None

    x86_cmp: dict[str, Any] = {}
    ref_cpu_path = repo_dir / "docs" / "kor-kamera" / "cpu_raw.json"
    ref_tidl_path = repo_dir / "docs" / "kor-kamera" / "tidl_raw.json"
    if ref_cpu_path.is_file():
        ref_cpu_raw = json.loads(ref_cpu_path.read_text(encoding="utf-8"))
        x86_cmp["cpu_vs_x86_cpu"] = _compare_pair_runs(cpu_raw, ref_cpu_raw)
    if run_tidl and tidl_raw is not None and ref_tidl_path.is_file():
        ref_tidl_raw = json.loads(ref_tidl_path.read_text(encoding="utf-8"))
        x86_cmp["tidl_vs_x86_tidl"] = _compare_pair_runs(tidl_raw, ref_tidl_raw)

    # Extract hardware details cleanly (no paths/hostnames)
    cihaz_det: dict[str, Any] = {}
    paket_det: dict[str, Any] = {}
    tidl_pre_det: dict[str, Any] = {}
    if args.pc_prova:
        paket_det = (pre_report.get("paket") or {}).get("detay") or {}
    else:
        for adim in pre_report.get("adimlar") or []:
            if adim.get("adim") == "cihaz":
                cihaz_det = adim.get("detay") or {}
            elif adim.get("adim") == "paket":
                paket_det = adim.get("detay") or {}
            elif adim.get("adim") == "tidl":
                tidl_pre_det = adim.get("detay") or {}

    failures: list[str] = []
    if cpu_raw.get("engine_name") != "OpenCV CPU":
        failures.append(f"Beklenmeyen CPU motor adi: {cpu_raw.get('engine_name')}")
    if run_tidl and tidl_raw is not None and tidl_raw.get("engine_name") != "TIDL EP":
        failures.append(f"Beklenmeyen TIDL motor adi: {tidl_raw.get('engine_name')}")

    for lbl, s_obj in (("cpu", cpu_sum),) + ((("tidl", tidl_sum),) if tidl_sum is not None else ()):
        if s_obj["kabul_edilen_cift"] != 240:
            failures.append(f"{lbl}: kabul_edilen_cift={s_obj['kabul_edilen_cift']} != 240")
        if s_obj["olumsuz_kontroller"]["reddedilen"] != 24:
            failures.append(f"{lbl}: olumsuz red={s_obj['olumsuz_kontroller']['reddedilen']} != 24")
        if not s_obj["olumsuz_kontroller"]["kayip_marker_dogrulandi"]:
            failures.append(f"{lbl}: gizli_kose kayip marker dogrulamasi basarisiz")
        if s_obj["kacan_kit"] != 0:
            failures.append(f"{lbl}: kacan_kit={s_obj['kacan_kit']} != 0")
        if s_obj["yanlis_alarm"] != 0:
            failures.append(f"{lbl}: yanlis_alarm={s_obj['yanlis_alarm']} != 0")
        if s_obj["duzeltme_onerileri"]["yanlis_tekil_oneri"] != 0:
            failures.append(f"{lbl}: yanlis_tekil_oneri={s_obj['duzeltme_onerileri']['yanlis_tekil_oneri']} != 0")

    if same_board_cmp is not None:
        if not same_board_cmp["ayni_dataset_jpeg_sha256"]:
            failures.append("Ayni kartta CPU ve TIDL dataset_jpeg_sha256 uyusmuyor")
        if same_board_cmp["degisen_goz_sayisi"] != 0:
            failures.append(f"Ayni kart CPU vs TIDL degisen_goz_sayisi={same_board_cmp['degisen_goz_sayisi']} != 0")
        if same_board_cmp["degisen_eylem_cift_sayisi"] != 0:
            failures.append(
                f"Ayni kart CPU vs TIDL degisen_eylem_cift_sayisi={same_board_cmp['degisen_eylem_cift_sayisi']} != 0"
            )
        if same_board_cmp["olumsuz_kontrol_farki"] != 0:
            failures.append(f"Ayni kart CPU vs TIDL olumsuz_kontrol_farki={same_board_cmp['olumsuz_kontrol_farki']} != 0")

    dataset_jpeg_sha = cpu_raw.get("dataset_jpeg_sha256")
    mod_name = "o1_gercek" if not args.pc_prova else ("pc_prova_tidl_emulasyon" if args.tidl_de_kos else "pc_prova_cpu")
    total_wall_s = time.perf_counter() - t0_total

    ozet = {
        "mod": mod_name,
        "denetim_gecti": len(failures) == 0,
        "hatalar": failures,
        "donanim": {
            "os": platform.system(),
            "arch": platform.machine(),
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "soc": cihaz_det.get("soc"),
            "kart_teyitli": bool(cihaz_det.get("kart_teyitli", False)),
            "sdk_ortami": bool(cihaz_det.get("sdk_ortami", False)),
            "paket_int16": paket_det,
            "tidl_on_kontrol": tidl_pre_det if tidl_pre_det else None,
        },
        "protokol": {
            "protokol_sha256": protokol_sha256,
            "kod_sha256": kod_sha256,
            "git_commit": git_info["commit"],
            "git_kirli": git_info["kirli"],
            "tohumlar": {"master_seed": MASTER_SEED, "neg_seed": NEG_SEED},
            "esik": THRESHOLD,
            "sha256": {
                "yardimci_betik": _sha256_file(Path(__file__).resolve()),
                "kor_kamera_sinama": EXPECTED_SCRIPT_SHA,
                "model_onnx": EXPECTED_MODEL_SHA,
                "mat_png": EXPECTED_MAT_SHA,
                "plan_md": plan_sha,
                "ozet_ref_json": ozet_ref_sha,
                "core_py": core_sha,
                "tidl_py": tidl_sha,
                "o1_hazir_py": o1_hazir_sha,
            },
            "bcefdda_core_eslesti": core_sha == EXPECTED_CORE_BCEFDDA_SHA,
            "bcefdda_tidl_eslesti": tidl_sha == EXPECTED_TIDL_BCEFDDA_SHA,
            "bcefdda_o1_hazir_eslesti": o1_hazir_sha == EXPECTED_O1_HAZIR_SHA,
            "dataset_jpeg_sha256": dataset_jpeg_sha,
            "x86_linux_referans_jpeg_sha256": X86_LINUX_DATASET_JPEG_SHA,
            "x86_win_referans_jpeg_sha256": X86_WIN_DATASET_JPEG_SHA,
            "x86_linux_ile_ayni_jpeg": dataset_jpeg_sha == X86_LINUX_DATASET_JPEG_SHA,
            "x86_win_ile_ayni_jpeg": dataset_jpeg_sha == X86_WIN_DATASET_JPEG_SHA,
        },
        "sure_sn": {
            "cpu_sn": round(cpu_wall_s, 3),
            "tidl_sn": round(tidl_wall_s, 3) if tidl_wall_s is not None else None,
            "prob_sn": probe["sure_sn"],
            "toplam_sn": round(total_wall_s, 3),
        },
        "cpu": cpu_sum,
        "tidl": tidl_sum,
        "ayni_kart_cpu_vs_tidl": same_board_cmp,
        "x86_referans_karsilastirma": x86_cmp,
        "arm_x86_kare_probu": probe,
        "sinirlar": [
            "Sentetik A4 kamera zinciridir; gercek mercek bozulmasi, parlama, ortam golgesi ve 3B metal yansimasi yerine gecmez (docs/SAHA.md gerekir).",
            "ARM (aarch64) ile x86_64 arasinda OpenCV warpPerspective/GaussianBlur/libjpeg-turbo NEON-AVX2 sayisal farki nedeniyle ayni tohum ve altlik PNG ile uretilen dataset_jpeg_sha256 bayt duzeyinde farkli cikabilir; bu fark dataset_jpeg_sha256, arm_x86_kare_probu ve x86 cpu_raw/tidl_raw mesafe farki uzerinden acikca raporlanir. Ayni karttaki CPU ve TIDL gecisleri birebir ayni dataset_jpeg_sha256 kare dizisinde calisir.",
            "Dondurulmus training/kor_kamera_sinama.py (b0f2cff9) degistirilmeden cagrildigi icin compare_raw.json icindeki eski 'tidl_int16_host_emulasyon' anahtari ve 'uyari' metni o betikten kalmadir; gercek O1 donanim ve TIDL kaniti bu o1_kor_ozet.json icindeki donanim ve tidl bloklarindadir.",
            "gecikme_ms yalnizca encode(ref)+encode(now)+compare() suresini olcer; core.align() gecikmesi arm_x86_kare_probu.align_ms icinde, uctan uca sure sure_sn icinde verilir.",
            "bcefdda surumundeki eylem-v2 kurali, dondurulmus f478663 cpu_raw.json kaydina kiyasla k236_karisik ciftindeki 1/266 tekil yanlis tasima onerisini 0/266 duzeyine dusurur; 12 goz sinif tahmini ve 0,20 karar esigi degismemistir.",
        ],
    }

    ozet_json_path = cikti_dir / "o1_kor_ozet.json"
    ozet_md_path = cikti_dir / "o1_kor_ozet.md"
    ozet_json_path.write_text(json.dumps(ozet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    ozet_md_path.write_text(_render_markdown(ozet), encoding="utf-8", newline="\n")

    durum = "GECTI" if ozet["denetim_gecti"] else "BASARISIZ"
    print(
        f"SONUC={durum} mod={mod_name} protokol={protokol_sha256[:12]} "
        f"jpeg={str(dataset_jpeg_sha)[:12]} cpu_f1={cpu_sum['hata_makro_f1']:.6f} "
        f"neg={cpu_sum['olumsuz_kontroller']['reddedilen']}/24 "
        f"yanlis_oneri={cpu_sum['duzeltme_onerileri']['yanlis_tekil_oneri']}/{cpu_sum['duzeltme_onerileri']['toplam_tekil_oneri']}"
    )
    if same_board_cmp is not None:
        print(
            f"AYNI_KART_CPU_VS_TIDL ayni_jpeg={same_board_cmp['ayni_dataset_jpeg_sha256']} "
            f"degisen_goz={same_board_cmp['degisen_goz_sayisi']}/{same_board_cmp['ortak_goz_sayisi']} "
            f"degisen_eylem={same_board_cmp['degisen_eylem_cift_sayisi']}/{same_board_cmp['ortak_kabul_edilen_cift']} "
            f"maks_mesafe_farki={same_board_cmp['max_abs_mesafe_farki']} "
            f"hizlanma={same_board_cmp.get('tidl_hizlanma')}x"
        )
    if failures:
        for f_msg in failures:
            print(f"HATA: {f_msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
